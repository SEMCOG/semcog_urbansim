import os
import gc
import time
import ctypes
import resource
import yaml
import operator
from multiprocessing import Pool
from collections import defaultdict
import pickle

import numpy as np
import random
import orca
import pandana as pdna
import pandas as pd
from urbansim.models import transition, relocation
from urbansim.utils import misc, networks
from urbansim_parcels import utils as parcel_utils
from forecast_estimation.utils import load_taz_vars_from_orca

import assumptions
import checkpoint_targets
import resume_state
import demolition_stock
import phasing
import res_capacity
import vacancy_floor
import type_mix
import utils
import lcm_utils
import input_paths
from functools import reduce

# set configs if they are not set
if not orca.is_injectable('hlcm_model_path'):
    orca.add_injectable('hlcm_model_path', input_paths.HLCM_MODEL_DIR)

if not orca.is_injectable('elcm_model_path'):
    orca.add_injectable('elcm_model_path', input_paths.ELCM_MODEL_DIR)

if not orca.is_injectable('yaml_configs'):
    orca.add_injectable('yaml_configs', 'yaml_configs_elcm_hlcm.yaml')

if not orca.is_injectable('ENABLE_SCENARIO'):
    orca.add_injectable('ENABLE_SCENARIO', False)

if not orca.is_injectable('repm_estimation_only'):
    orca.add_injectable('repm_estimation_only', False)

import dataset
import variables

# Setup Scenario controls
if orca.get_injectable('ENABLE_SCENARIO'):
    hh_controls_path = orca.get_injectable('scenario_hh_control_path')
    new_hh_controls = pd.read_csv(hh_controls_path, index_col=0)
    orca.add_table('annual_household_control_totals', new_hh_controls)

    # Scenario population still ships as TOTAL population -> loaded as the legacy
    # remi_pop_total table. households_transition falls back to it (with a
    # warning) while allow_total_pop_fallback is True. For a scenario run with
    # allow_total_pop_fallback=False, provide a household-population scenario file
    # and register it as `remi_hh_pop` instead.
    remi_total_pop_path = orca.get_injectable('scenario_remi_total_pop')
    new_remi_total_pop = pd.read_csv(remi_total_pop_path, index_col=0)
    orca.add_table('remi_pop_total', new_remi_total_pop)

    if orca.is_injectable('scenario_emp_control_path'):
        emp_controls_path = orca.get_injectable('scenario_emp_control_path')
        new_emp_controls = pd.read_csv(emp_controls_path, index_col=0)
        orca.add_table('annual_employment_control_totals', new_emp_controls)

# Set up location choice model objects.
# Register as injectable to be used throughout simulation
hh_location_choice_models, emp_location_choice_models = {}, {}
hlcm_step_names = []
elcm_step_names = []
model_configs = {}

if not orca.get_injectable('repm_estimation_only'):
    hlcm_model_path = orca.get_injectable('hlcm_model_path')
    elcm_model_path = orca.get_injectable('elcm_model_path')
    yaml_configs = orca.get_injectable('yaml_configs')

    # load hlcm model config from path and save to yaml
    lcm_utils.load_hlcm_model_configs_from_path(hlcm_model_path, yaml_configs)
    lcm_utils.load_elcm_model_configs_from_path(elcm_model_path, yaml_configs)

    # load model_configs
    model_configs = lcm_utils.get_model_category_configs(yaml_configs)

    for model_category_name, model_category_attributes in model_configs.items():
        if model_category_attributes["model_type"] == "location_choice":
            model_config_files = model_category_attributes["config_filenames"]

            for model_config in model_config_files:

                if model_category_name == "hlcm":
                    # load torch-based hlcm model
                    model = lcm_utils.load_torch_lcm(os.path.join(hlcm_model_path, 'pts', model_config), model_category_attributes)
                    hlcm_step_names.append(model_config)
                    hh_location_choice_models[model_config] = model

                if model_category_name == "elcm":
                    # load torch-based elcm model
                    model = lcm_utils.load_torch_lcm(os.path.join(elcm_model_path, 'pts', model_config), model_category_attributes)
                    elcm_step_names.append(model_config)
                    emp_location_choice_models[model_config] = model
else:
    print("Skipping HLCM/ELCM setup for REPM estimation.")

orca.add_injectable("hh_location_choice_models", hh_location_choice_models)
orca.add_injectable("emp_location_choice_models", emp_location_choice_models)

# sort hlcm by name, will follow large_area -> first_cat -> second_cat -> third_cat
orca.add_injectable("hlcm_step_names", sorted(hlcm_step_names))

# sort elcm: run elcm by specific job_sector sequence defined below
elcm_sector_order = [3, 6, 10, 11, 14, 9, 4, 2, 5, 16, 17, 8]
elcm_sector_order = {sector: idx for idx, sector in enumerate(elcm_sector_order)}
orca.add_injectable(
    "elcm_step_names",
    sorted(elcm_step_names, key=lambda x: elcm_sector_order[int(x.split('.')[0].split('_')[-1][6:])]),
)

for name, model in list(hh_location_choice_models.items()):
    lcm_utils.register_hlcm_model_step(
        name, alt_capacity=model_configs['hlcm']['vacant_variable'],
        hlcm_calibration_config=model_configs['hlcm'].get('calibration'))

def hb_random_sectors():
    return [int(x) for x in ((model_configs.get('elcm') or {}).get('home_based_random') or {}).get('sectors') or []]


for name, model in list(emp_location_choice_models.items()):
    lcm_utils.register_elcm_model_step(
        name, 
        alt_capacity=model_configs['elcm']['vacant_variable'], 
        elcm_calibration_config=model_configs['elcm']['calibration'],
        impute_config=model_configs['elcm'].get('new_building_features'),
        elcm_event_boost_config=model_configs['elcm'].get('event_boost'),
        hb_random_sectors=hb_random_sectors(),
    )


@orca.step()
def log_memory(year):
    """Lightweight OOM-diagnosis probe. Logs current + peak process RSS and the
    resident size of the largest orca tables. Insert by name in the orca.run step
    list wherever a memory checkpoint is wanted (it can appear multiple times; the
    step-timing line just above each entry identifies which phase it follows).
    All heavy steps now run single-process, so self RSS is the whole footprint.
    """
    ps = os.sysconf("SC_PAGE_SIZE")
    with open("/proc/self/statm") as f:
        cur = int(f.read().split()[1]) * ps / 1024 ** 3
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2  # KB->GB
    # top orca tables by resident MB (local frames only; skip derived recompute)
    sizes = []
    for tname in orca.list_tables():
        try:
            w = orca.get_table(tname)
            cols = getattr(w, "local_columns", None)
            if not cols:
                continue
            mb = w.to_frame(cols).memory_usage(deep=True).sum() / 1024 ** 2
            sizes.append((mb, tname))
        except Exception:
            continue
    sizes.sort(reverse=True)
    top = ", ".join(f"{n}={mb:.0f}MB" for mb, n in sizes[:6])
    # orca memoization-cache footprint — the suspected year-over-year accumulation.
    # If this grows ~+4GB/yr while `top tables` stay flat, the leak is the cache
    # (which clear_iteration_cache targets); if it stays flat while RSS climbs,
    # the growth is allocator fragmentation instead.
    n_cols, cache_gb = _orca_cache_footprint()
    msg = (f"[MEM] year={year} cur_rss={cur:.1f}GB peak_rss={peak:.1f}GB "
           f"cache={cache_gb:.1f}GB/{n_cols}cols | top tables: {top}")
    utils.run_log(msg)
    print(msg, flush=True)


def _orca_cache_footprint():
    """(n_cached_columns, total_GB) held in orca's column/table memo caches.
    Returns (0, 0.0) if orca internals aren't shaped as expected."""
    try:
        from orca import orca as _oc
        n = len(_oc._COLUMN_CACHE)
        b = 0
        for ci in _oc._COLUMN_CACHE.values():
            v = getattr(ci, "value", None)
            if hasattr(v, "memory_usage"):
                mu = v.memory_usage(deep=True)
                b += int(mu.sum()) if hasattr(mu, "sum") else int(mu)
        for ci in _oc._TABLE_CACHE.values():
            v = getattr(ci, "value", None)
            fr = getattr(v, "local", v)  # DataFrameWrapper.local, else raw df
            if hasattr(fr, "memory_usage"):
                b += int(fr.memory_usage(deep=True).sum())
        return n, b / 1024 ** 3
    except Exception:
        return 0, 0.0


@orca.step()
def check_stop_file(year):
    """First step of each year: stop before this year when <run h5 without .h5>.STOP exists
    (resume_state.check_stop); the run can then resume from the year before (SEMCOG_RESUME)."""
    msg = resume_state.check_stop(year)
    if msg:
        utils.run_log(msg)
        raise SystemExit(msg)


@orca.step()
def clear_iteration_cache(year, base_year):
    """Tier-1 memory control. At each year boundary, drop orca's memoized derived
    tables/columns so a duplicate set does not accumulate every year as the big
    tables (buildings/households/persons/jobs) are replaced via add_table.

    Safe because stored tables (add_table) and stored injectables (add_injectable)
    are NOT memoized and are therefore preserved — this includes the base tables,
    the loaded HLCM/ELCM models, and the cross-year trend state
    (taz_sim_trend_by_year, job_btype_baseyear_prob_matrix,
    tract_hh_type_base_ratios). Cached columns are pure functions of the current
    tables, so recomputing them next access yields identical values.

    After clearing, force a GC pass and return freed heap arenas to the OS
    (malloc_trim) so resident memory actually drops rather than being retained by
    the allocator. Skipped on the first simulated year (nothing accumulated yet).
    """
    if year <= base_year + 1:
        return
    n_before, gb_before = _orca_cache_footprint()
    orca.clear_cache()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    msg = (f"[clear_cache] year={year}: cleared {n_before} cached cols "
           f"(~{gb_before:.1f}GB of memo cache)")
    utils.run_log(msg)
    print(msg, flush=True)


@orca.step()
def elcm_home_based(jobs, households):
    # sectors in elcm.home_based_random: new home-based jobs go to random households
    sec = hb_random_sectors()
    if not sec:
        return
    j = jobs.to_frame(["building_id", "home_based_status", "large_area_id", "sector_id"])
    hh = households.to_frame(["building_id", "large_area_id", "sp_filter"])
    bid = lcm_utils.hb_random_place(j, hh, sec)
    if len(bid):
        jobs.update_col_from_series("building_id", bid, cast=True)
    print("[elcm_home_based] sectors %s: %d jobs placed" % (sec, len(bid)), flush=True)


def _city_pop_cfg():
    return (model_configs['hlcm'].get('calibration') or {}).get('city_pop_rebalance') or {}


def _city_pop_dir():
    d = os.path.join(orca.get_injectable("data_out_dir"), "city_pop_rebalance")
    if not os.path.isdir(d):  # first time: a copy of the targets used (from memory)
        os.makedirs(d)
        for k in ("city_hh_targets", "city_hh_pop_targets"):
            orca.get_injectable(k).to_csv(
                os.path.join(d, os.path.basename(orca.get_injectable(k + "_path"))), index=False)
    return d


def _rebalance_log(step, year, settings, r, left, detail, n_show=10):
    """Append one step x year block to <run>/diagnostics/target_rebalance_log.log: settings,
    target check (scaled groups), result, what is left off target (largest first), detail file."""
    d = os.path.join(orca.get_injectable("data_out_dir"), "diagnostics")
    os.makedirs(d, exist_ok=True)
    ck = r["check"]
    L = ["=" * 100, "%d %s | %s | %s" % (year, step, time.strftime("%Y-%m-%d %H:%M:%S"),
                                          ", ".join("%s %s" % kv for kv in settings.items()))]
    # target check: none (filled year / no control), all within, or the scaled groups
    if not len(ck):
        L.append("target check: none this year (filled year or no control)")
    else:
        L.append("target check: %d groups, %d scaled to the control" % (len(ck), int(ck.scaled.sum())))
        L += ["  " + w.replace("!!! ", "") for w in r["warnings"]]
    L.append("result: " + r["summary"])
    # left off target after the moves, largest first
    for kind, g in left.items():
        L.append("left off target, %s: %d" % (kind, len(g)))
        for k, x in g.reindex(g["gap"].abs().sort_values(ascending=False).index).head(n_show).iterrows():
            L.append("  %-40s target %10.1f  after %10.0f  gap %+8.1f"
                     % (k if not isinstance(k, tuple) else " / ".join(map(str, k)),
                        x["target"], x["after"], x["gap"]))
    L.append("detail: " + detail)
    with open(os.path.join(d, "target_rebalance_log.log"), "a") as f:
        f.write("\n".join(L) + "\n")


def _left_off(log, t, a, band, la=True):
    """Rows of a rebalance log still off target after the moves (|after - target| > band)."""
    g = pd.DataFrame({"target": log[t], "after": log[a], "gap": log[a] - log[t]})
    if la:
        g.index = ["LA %s %s" % (l, i if not isinstance(i, tuple) else " / ".join(map(str, i)))
                   for l, i in zip(log["large_area_id"], log.index)]
    return g[g["gap"].abs() > band]


@orca.step("hh_pop_rebalance")
def hh_pop_rebalance_step(year, households, buildings, annual_household_control_totals):
    # after HLCM: unit HH / HH pop targets checked against the large-area controls (scaled with a
    # warning when off), then shifts / swaps of whole households between target units of a large
    # area. The work is utils.rebalance_city_households; this step feeds it and writes back.
    cfg = _city_pop_cfg()  # settings: pop_tolerance, check_tolerance
    ct = annual_household_control_totals.to_frame(["large_area_id", "total_number_of_households"])
    c_hh = ct[ct.index == year].groupby("large_area_id")["total_number_of_households"].sum()  # LA HH control
    c_pop = _resolve_hh_pop_target().to_frame()[str(year)]  # LA HH pop control
    r = utils.rebalance_city_households(  # check + rebalance on the orca tables, read only
        households, buildings, year,
        orca.get_injectable("city_hh_targets"), orca.get_injectable("city_hh_pop_targets"),  # in memory
        c_hh=c_hh, c_pop=c_pop,
        pop_tol=float(cfg.get("pop_tolerance", 10)),  # pop gap band left alone, persons
        check_tol=float(cfg.get("check_tolerance", 0.001)),  # target sum vs control
        rng=utils.get_rng("hh_pop_rebalance", year))
    f = os.path.join(_city_pop_dir(), "target_check.csv")
    r["check"].to_csv(f, mode="a", header=not os.path.exists(f), index=False)  # append check rows
    for msg in r["warnings"]:  # warn per scaled LA
        print("!" * 100 + "\n" + msg + "\n" + "!" * 100, flush=True)
        utils.run_log(msg)
    if len(r["moved"]):
        households.update_col_from_series(  # write moved rows only
            "building_id", r["building_id"].loc[r["moved"]], cast=True)
        if "vacant_residential_units" in buildings.local_columns:  # stored vacancy: apply the change
            d = r["occupied"]  # household change by building
            v = buildings.local["vacant_residential_units"].loc[d.index] - d
            buildings.update_col_from_series("vacant_residential_units", v, cast=True)
        for (t, c), w in orca.orca._COLUMNS.items():  # drop stale household / person columns
            if t in ("households", "persons"):
                w.clear_cached()
    r["log"].to_csv(os.path.join(_city_pop_dir(), "%d.csv" % year))  # per-unit log
    print(r["summary"], flush=True)
    utils.run_log(r["summary"])
    tol = float(cfg.get("pop_tolerance", 10))
    _rebalance_log("hh_pop_rebalance", year,  # diagnostics/target_rebalance_log.log
                   {"pop_tolerance": tol, "check_tolerance": cfg.get("check_tolerance", 0.001)}, r,
                   {"households (beyond 0.5)": _left_off(r["log"], "target_hh", "hh_after", 0.5),
                    "HH pop (beyond %g persons)" % tol: _left_off(r["log"], "target_pop", "pop_after", tol)},
                   "city_pop_rebalance/%d.csv" % year)


def _city_job_dir():
    d = os.path.join(orca.get_injectable("data_out_dir"), "city_job_rebalance")
    if not os.path.isdir(d):  # first time: a copy of the targets used (from memory)
        os.makedirs(d)
        orca.get_injectable("city_job_targets").to_csv(
            os.path.join(d, os.path.basename(orca.get_injectable("city_job_targets_path"))), index=False)
    return d


@orca.step("job_rebalance")
def job_rebalance_step(year, jobs, buildings, annual_employment_control_totals, refiner_events):
    # after ELCM + job scaling: unit job targets by sector x home-based status checked against the
    # large-area controls (scaled with a warning when off), then job shifts between target units
    # of a large area. The work is utils.rebalance_city_jobs; this step feeds it and writes back.
    cfg = model_configs['elcm'].get('city_job_rebalance') or {}  # settings (model_structure.yaml)
    ct = annual_employment_control_totals.to_frame(["large_area_id", "total_number_of_jobs"]).reset_index()
    ct = ct[ct.year == year].astype({"large_area_id": int, "sector_id": int, "home_based_status": int})
    c = ct.groupby(["large_area_id"] + utils.JOB_TARGET_KEYS)["total_number_of_jobs"].sum()  # LA control
    closed = []  # buildings with known jobs (refiner job records, any year): their jobs stay
    if cfg.get("keep_refiner_job_buildings", True):
        rf = refiner_events.to_frame()
        bq = buildings.to_frame([c for c in ["event_id"] if c in buildings.columns])  # index building_id
        for expr in rf.loc[rf.agents == "jobs", "location_expression"].unique():
            closed.extend(bq.query(expr).index.tolist())
        closed = sorted(set(closed))
        print("[job_rebalance closed] %d: %d refiner job buildings closed" % (year, len(closed)), flush=True)
    r = utils.rebalance_city_jobs(  # check + rebalance on the orca tables, read only
        jobs, buildings, year, orca.get_injectable("city_job_targets"), controls=c,  # in memory
        large_areas=cfg.get("large_areas"),  # large areas rebalanced; others pass through
        tol=float(cfg.get("tolerance", 5)),  # job gap band left alone, jobs
        check_tol=float(cfg.get("check_tolerance", 0.001)),  # target sum vs control
        hb_per_unit=int(cfg.get("home_based_per_unit", 2)),  # home-based jobs per occupied unit
        # protected building types (sp_filter -1 for the LCMs/demolition): open to this step
        open_btypes=list(assumptions.PROTECTED_BTYPES) if cfg.get("move_protected_btypes", True) else [],
        closed_buildings=closed,  # refiner job buildings: closed even when their type is open
        rng=utils.get_rng("job_rebalance", year))
    f = os.path.join(_city_job_dir(), "target_check.csv")
    r["check"].to_csv(f, mode="a", header=not os.path.exists(f), index=False)  # append check rows
    for msg in r["warnings"]:  # warn per scaled LA x sector x status
        print("!" * 100 + "\n" + msg + "\n" + "!" * 100, flush=True)
        utils.run_log(msg)
    if len(r["moved"]):
        jobs.update_col_from_series(  # write moved rows only
            "building_id", r["building_id"].loc[r["moved"]], cast=True)
        for (t, c_), w in orca.orca._COLUMNS.items():  # drop stale job / building job columns
            if t == "jobs" or (t == "buildings" and "job" in c_):
                w.clear_cached()
    r["log"].to_csv(os.path.join(_city_job_dir(), "%d.csv" % year))  # per unit x group log
    print(r["summary"], flush=True)
    utils.run_log(r["summary"])
    tol = float(cfg.get("tolerance", 5))
    _rebalance_log("job_rebalance", year,  # diagnostics/target_rebalance_log.log
                   {"large_areas": cfg.get("large_areas"), "tolerance": tol,
                    "check_tolerance": cfg.get("check_tolerance", 0.001)}, r,
                   {"city / sector / home-based (beyond %g jobs)" % tol:
                        _left_off(r["log"], "target", "jobs_after", tol)},
                   "city_job_rebalance/%d.csv" % year)


@orca.injectable("mcd_hu_sampling_config")
def mcd_hu_sampling_config():
    # load mcd_hu_sampling step config file
    with open(os.path.join(misc.configs_dir(), "mcd_hu_sampling.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
        return cfg


@orca.step()
def mcd_hu_sampling(buildings, households, mcd_total, bg_hh_increase):
    """
    Apply the mcd total forecast to Limit and calculate the pool of housing 
    units to match the distribution of the mcd_total growth table for the MCD
    Parameters
    ----------
    buildings : orca.DataFrameWrapper
        Buildings table 
    households : orca.DataFrameWrapper
        Households table 
    mcd_total : orca.DataFrameWrapper
        MCD total table
    bg_hh_increase : orca.DataFrameWrapper
        hh growth trend by block groups
    Returns
    -------
    None
    """
    # get current year
    year = orca.get_injectable("year")

    # get config
    config = orca.get_injectable("mcd_hu_sampling_config")
    vacant_variable = config["vacant_variable"]

    # get housing unit table from buildings
    blds = buildings.to_frame(
        [
            "building_id",
            "large_area_id",
            "semmcd",
            vacant_variable,
            "building_age",
            "geoid",
            "mcd_model_quota",
            "hu_filter",
            "sp_filter",
        ]
    )
    # get vacant units with index and value >0
    vacant_units = blds[vacant_variable]
    vacant_units = vacant_units[vacant_units.index.values >= 0]
    vacant_units = vacant_units[vacant_units > 0]

    # generate housing units from vacant units
    indexes = np.repeat(vacant_units.index.values, vacant_units.values.astype("int"))
    housing_units = blds.loc[indexes]

    # the mcd_total for year
    mcd_total = mcd_total.to_frame([str(year)])

    # get current inplaced households
    hh = households.to_frame(["semmcd", "building_id"])
    hh = hh[hh.building_id != -1]

    # groupby semmcd and get count
    hh_by_city = hh.groupby("semmcd").size()

    # get the expected growth
    # growth = target_year_hh - current_hh
    mcd_growth = mcd_total[str(year)] - hh_by_city

    # temp set NaN growth to 0
    if mcd_growth.isna().sum() > 0:
        print("Warning: NaN exists in mcd_growth, replaced them with 0")
    mcd_growth = mcd_growth.fillna(0).astype(int)

    # Calculate using Block group HH count trend data
    bg_hh_increase = bg_hh_increase.to_frame()
    # use occupied, 3 year window trend = y_i - y_i-3
    bg_trend = bg_hh_increase.occupied - bg_hh_increase.previous_occupied
    bg_trend_norm_by_bg = (bg_trend - bg_trend.mean()) / bg_trend.std()
    bg_trend_norm_by_bg.name = "bg_trend"

    # init output mcd_model_quota Series
    new_units = pd.Series()

    # only selecting growth > 0
    mcd_growth = mcd_growth[mcd_growth > 0]

    # loop through mcd growth target
    for city in mcd_growth.index:
        # for each city, make n_units = n_choosers
        # sorted housing units by year built and bg growth trend

        # get valid city housing units for sampling
        city_units = housing_units[
            (housing_units.semmcd == city)
            & (
                # only sampling hu_filter == 0
                housing_units.hu_filter == 0
            )
            & (
                # only sampling sp_filter >= 0
                housing_units.sp_filter >= 0
            )
        ]

        # building_age normalized
        building_age = city_units.building_age
        building_age_norm = (building_age - building_age.mean()) / building_age.std()

        # bg trend normalized
        bg_trend_norm = (
            city_units[["geoid"]]
            .join(bg_trend_norm_by_bg, how="left", on="geoid")
            .bg_trend
        ).fillna(0)

        # sum of normalized score
        normalized_score = (-building_age_norm) + bg_trend_norm

        # set name to score
        normalized_score.name = "score"

        # use absolute index for sorting
        normalized_score = normalized_score.reset_index()

        # sorted by the score from high to low
        normalized_score = normalized_score.sort_values(
            by="score", ascending=False, ignore_index=False
        )

        # apply sorted index back to city_units
        city_units = city_units.iloc[normalized_score.index]
        # .sort_values(by='building_age', ascending=True)

        # pick the top k units
        growth = mcd_growth.loc[city]
        selected_units = city_units.iloc[:growth]
        if selected_units.shape[0] != growth:
            # mcd didn't match target due to lack of HU
            print(
                "MCD %s have %s housing unit but expected growth is %s"
                % (city, selected_units.shape[0], growth)
            )
        new_units = pd.concat([new_units, selected_units])
    
    # TODO: check if quota is greater or equal to #of unplaced households 
    la_ids = blds.large_area_id.unique()
    h = households.local
    for la_id in la_ids:
        la_quota = new_units[new_units.large_area_id == la_id].shape[0]
        la_unplaced_hh = h[(h.large_area_id == la_id) & (h.building_id == -1)].shape[0]
        print( "%s: la_quota %s la_unplaced_hh %s" % (la_id, la_quota, la_unplaced_hh))
        if la_quota < la_unplaced_hh: 
            # not enough la_quota for unplaced hhs
            # sample LA housing units to match
            diff = la_unplaced_hh - la_quota
            la_housing_units = housing_units[
                (housing_units.large_area_id == la_id)
                & (housing_units.hu_filter == 0) # housing units should be filtered
                & (housing_units.sp_filter >= 0)
            ]
            la_new_units = new_units[new_units.large_area_id == la_id]
            rem = la_housing_units.index.value_counts().sub( la_new_units.index.value_counts(), fill_value=0).astype(int)
            rem_by_bid = rem[(rem > 0)]
            print( "%s missing %s HU: total remaining vacancy of %s" % (la_id, diff, rem_by_bid.sum()))
            while diff > 0:
                # TODO: rem_by_bid may be empty
                picked = rem_by_bid[rem_by_bid > 0].sample(1).index[0]
                rem_by_bid.loc[picked] = rem_by_bid.loc[picked] - 1
                new_units = pd.concat([new_units, blds.loc[[picked]]])
                diff -= 1

    # add mcd model quota to building table
    quota = new_units.index.value_counts()

    # !!important!! clean-up mcd_model_quota from last year before updating it
    buildings.update_col_from_series(
        "mcd_model_quota", pd.Series(0, index=blds.index), cast=True
    )

    # init new mcd_model_quota
    mcd_model_quota = pd.Series(0, index=blds.index)
    mcd_model_quota.loc[quota.index] = quota.values

    # update mcd_model_quota in buildings table
    buildings.update_col_from_series("mcd_model_quota", mcd_model_quota, cast=True)


@orca.step()
def update_bg_hh_increase(bg_hh_increase, households):
    """
    Update the block group household growth trend table used in the MCD sampling process.

    Args:
        bg_hh_increase (DataFrameWrapper): Blockgroup household growth trend table.
        households (DataFrameWrapper): Households table.

    Returns:
        None
    """
    base_year = orca.get_injectable("base_year")
    year = orca.get_injectable("year")
    year_diff = year - base_year
    hh = households.to_frame(["geoid"]).reset_index()
    hh_by_bg = hh.groupby("geoid").count().household_id
    bg_hh = bg_hh_increase.to_frame()

    # Move occupied hh count one year down
    # 2->3, 1->2, 0->1
    bg_hh["occupied_year_minus_3"] = bg_hh["occupied_year_minus_2"]
    bg_hh["occupied_year_minus_2"] = bg_hh["occupied_year_minus_1"]
    bg_hh["occupied_year_minus_1"] = hh_by_bg.fillna(0).astype("int")

    # If the first few years, save the bg summary and use 2014 and 2019 data
    if year_diff > 4:
        # Update columns used for trend analysis
        bg_hh["occupied"] = hh_by_bg
        bg_hh["previous_occupied"] = bg_hh["occupied_year_minus_3"]

    # Update bg_hh_increase table
    orca.add_table("bg_hh_increase", bg_hh)

@orca.step()
def init_taz_hlcm_trend_by_year():
    """Initialize the taz_sim_trend_by_year injectable."""
    # init taz totals object
    taz_sim_trend_by_year = {}

    if not orca.is_table('taz_hlcm_trend_by_year'):
        raise RuntimeError(
            "Input HDF must include taz_hlcm_trend_by_year with the 2015 and "
            "2020 trend bases."
        )
    hist = orca.get_table('taz_hlcm_trend_by_year').to_frame()
    for yr, df in hist.groupby(level='year'):
        taz_sim_trend_by_year[str(int(yr))] = df.reset_index(level='year', drop=True)
    print('Loaded TAZ trend bases from input hdf:',
          sorted(taz_sim_trend_by_year))

    # initiating baseyear attribute df
    df_cur = load_taz_vars_from_orca()
    taz_sim_trend_by_year[str(orca.get_injectable("base_year"))] = df_cur
    print('Finishing loading TAZ vars from orca...')
    # a resumed run holds the checkpoint year in memory: take the base year and the
    # simulated years from the checkpoint (resume_state.py), and keep them in this run's h5
    saved = resume_state.taz_trend_years()
    if saved:
        taz_sim_trend_by_year.update(saved)
        print('TAZ trend years from the checkpoint:', sorted(saved))
    for yr in sorted(saved) or [str(orca.get_injectable("base_year"))]:
        resume_state.save_taz_trend(yr, taz_sim_trend_by_year[yr])

    # add to injectable
    orca.add_injectable('taz_sim_trend_by_year', taz_sim_trend_by_year)

    # init job sector and building type weights
    job_btype = orca.get_table('jobs').to_frame(['sector_id', 'building_type_id'])

    # Count occurrences
    joint_counts = job_btype.groupby(['building_type_id', 'sector_id']).size().unstack(fill_value=0)

    # Normalize across building types to get conditional probabilities
    prob_matrix = joint_counts.div(joint_counts.sum(axis=0), axis=1)
    orca.add_injectable('job_btype_baseyear_prob_matrix', prob_matrix)

    # Calculate baseyear TAZ households with_children ratio
    # and save to table tract_hh_type_base_ratios
    hh = orca.get_table("households")
    # hh_types = ['children_has_children', 'children_no_children']
    hh_segments = lcm_utils.get_hlcm_segment()
    # Initialize result dictionary
    result = {}
    for hh_types in hh_segments:
        hh_df = hh.to_frame(list(hh_types) + ['tract_id'])
        # Calculate total households by TAZ
        total_hh = hh_df.groupby("tract_id").size()
        # Households satisfying all hh_type == 1
        mask = np.logical_and.reduce([hh_df[hh_type] == 1 for hh_type in hh_types])
        # Count households of this type
        hh_type_count = hh_df.loc[mask, 'tract_id'].value_counts()
        # Compute ratio by TAZ
        tract_hh_type_ratio = (hh_type_count / total_hh).fillna(0).clip(0, 1)
        # Add to result dictionary
        result["tract_hh_type_ratio_%s" % "_".join(hh_types)] = tract_hh_type_ratio 
    # one-dimension marginals (tract_hh_type_ratio_income_lowinc and friends): the
    # calibrator's marginal option holds a single dimension harder than the joint
    # cell, which is 1/12 of a tract and too thin to push hard on
    for cat_vals in lcm_utils.get_hlcm_categories().values():
        for val in cat_vals:
            hh_df = hh.to_frame([val, 'tract_id'])
            cnt = hh_df.loc[hh_df[val] == 1, 'tract_id'].value_counts()
            result["tract_hh_type_ratio_%s" % val] = (cnt / total_hh).fillna(0).clip(0, 1)
    # household size classes per tract (lcm_utils size match: which placed household gets
    # which picked slot, models.hlcm.calibration.size_match)
    sz = hh.to_frame(['persons', 'tract_id', 'large_area_id'])
    sz['size_class'] = lcm_utils.size_class(sz.persons)
    for c in lcm_utils.SIZE_CLASSES:
        cnt = sz.loc[sz.size_class == c, 'tract_id'].value_counts()
        result["tract_size_ratio_%s" % c] = (cnt / total_hh).fillna(0).clip(0, 1)
    # base-year households per tract, the denominator of every ratio above: the
    # calibrator needs it to tell a thin cell from a drifting one
    result["tract_hh_total"] = total_hh
    # base-year share of each joint segment in each large area: the reference of the HLCM
    # pattern prior (models.hlcm.calibration.pattern_prior); index (large_area_id, segment var)
    la_share = {}
    for hh_types in hh_segments:
        hh_df = hh.to_frame(list(hh_types) + ['large_area_id'])
        mask = pd.Series(np.logical_and.reduce([hh_df[t] == 1 for t in hh_types]), index=hh_df.index)
        for la, v in mask.groupby(hh_df['large_area_id']).mean().items():
            la_share[(int(la), "tract_hh_type_ratio_%s" % "_".join(hh_types))] = float(v)
    for c in lcm_utils.SIZE_CLASSES:
        for la, v in (sz.size_class == c).groupby(sz.large_area_id).mean().items():
            la_share[(int(la), "tract_size_ratio_%s" % c)] = float(v)
    orca.add_injectable('hlcm_la_segment_base_shares', pd.Series(la_share, dtype='float64'))
    # Combine into DataFrame with TAZ as index
    tract_hh_type_base_ratios = pd.DataFrame(result).fillna(0)
    # Ensure tract_id is index
    tract_hh_type_base_ratios.index.name = "tract_id"
    # Register with Orca
    orca.add_table("tract_hh_type_base_ratios", tract_hh_type_base_ratios)

    _init_new_unit_fill_shares(hh_segments)

    # A resumed run holds the checkpoint year's households and jobs, so the targets built
    # above describe that year. Use the base-year targets saved in the checkpoint instead.
    resumed = orca.is_injectable("use_checkpoint") and orca.get_injectable("use_checkpoint")
    if orca.is_injectable("checkpoint_base_targets"):
        saved = orca.get_injectable("checkpoint_base_targets")
        for k in checkpoint_targets.TABLES:
            orca.add_table(k, saved[k])
        for k in checkpoint_targets.INJECTABLES:
            orca.add_injectable(k, saved[k])
        for k in checkpoint_targets.OPTIONAL:
            if saved.get(k) is not None:
                orca.add_injectable(k, saved[k])
            else:
                print("WARNING: checkpoint has no %s; it is rebuilt from the checkpoint year" % k)
        print("Base-year targets from the checkpoint: %s" % ", ".join(checkpoint_targets.NAMES))
    elif resumed:
        print("WARNING: checkpoint has no /%s; the HLCM tract calibrator, fill prior and ELCM "
              "building-type matrix use the checkpoint year as their base" % checkpoint_targets.GROUP)
    # save them in this run's h5, so a run resumed from it reads them back (not after a
    # resume without them: those are not base-year targets)
    if orca.is_injectable("run_h5") and (orca.is_injectable("checkpoint_base_targets") or not resumed):
        checkpoint_targets.save(orca.get_injectable("run_h5"), {
            k: (orca.get_table(k).to_frame() if k in checkpoint_targets.TABLES
                else orca.get_injectable(k))
            for k in checkpoint_targets.NAMES + checkpoint_targets.OPTIONAL})


# fill prior: how base-year households sort into recently built housing units
NEW_UNIT_VINTAGE = 10   # years back that count as "recently built"
NEW_UNIT_BANDS = 5      # unit-size bands per large area
NEW_UNIT_SHRINK_K = 30  # households; thin cells blend toward the large-area mean


def _init_new_unit_fill_shares(hh_segments, vintage=NEW_UNIT_VINTAGE,
                               bands=NEW_UNIT_BANDS, k=NEW_UNIT_SHRINK_K):
    """Base-year segment mix of recently built units, by large area, building type
    and unit-size band.

    Registers `new_unit_fill_shares` (the mix itself, for the calibrator's expected
    share), `new_unit_fill_ratios` (that mix over the large area's own new-stock
    mix, the score multiplier) and `sqft_band_cuts`. Bands are cut in square feet
    so they do not move as prices rise over the forecast.
    """
    base_year = orca.get_injectable("base_year")
    b = orca.get_table("buildings").to_frame(
        ["building_type_id", "sqft_per_unit", "year_built", "residential_units",
         "large_area_id"])
    b = b[b.residential_units > 0]
    qs = np.linspace(0, 1, bands + 1)[1:-1]
    cuts = {int(la): np.unique(g.sqft_per_unit.quantile(qs).to_numpy())
            for la, g in b.groupby("large_area_id")}
    orca.add_injectable("sqft_band_cuts", cuts)

    seg_cols = sorted({c for seg in hh_segments for c in seg})
    hh_all = orca.get_table("households").to_frame(seg_cols + ["building_id"])
    hh_all = hh_all.join(b[["building_type_id", "sqft_per_unit", "year_built",
                            "large_area_id"]], on="building_id", how="inner")
    # the denominator is an average unit of any vintage, so a new unit keeps the
    # base year's vintage premium instead of being normalized away against it
    hh = hh_all[hh_all.year_built > base_year - vintage]
    hh["band"] = lcm_utils.assign_sqft_band(hh.sqft_per_unit, hh.large_area_id, cuts)
    keys = ["large_area_id", "building_type_id", "band"]
    n = hh.groupby(keys).size()
    shares, ratios = {}, {}
    for seg in hh_segments:
        col = "tract_hh_type_ratio_%s" % "_".join(seg)
        m = np.logical_and.reduce([hh[c] == 1 for c in seg])
        share = (hh[m].groupby(keys).size().reindex(n.index).fillna(0) / n)
        m_all = np.logical_and.reduce([hh_all[c] == 1 for c in seg])
        la_share = pd.Series(m_all, index=hh_all.index).groupby(hh_all.large_area_id).mean()
        denom = la_share.reindex(n.index.get_level_values("large_area_id")).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            r = pd.Series(np.where(denom > 0, share.to_numpy() / denom, 1.0),
                          index=n.index)
        shares[col] = share
        ratios[col] = lcm_utils._hlcm_shrink_target(r.fillna(1.0), n, k=k)[0]
    orca.add_injectable("new_unit_fill_shares", pd.DataFrame(shares))
    orca.add_injectable("new_unit_fill_ratios", pd.DataFrame(ratios))
    print("[FillPrior] base-year mix of units built since %d: %d cells, "
          "%d households" % (base_year - vintage, len(n), len(hh)))


@orca.injectable(cache=True, cache_scope="iteration")
def new_unit_band_counts(buildings, base_year, sqft_band_cuts):
    """Residential units per tract, split on vintage and keyed by type and band."""
    b = buildings.to_frame(["tract_id", "building_type_id", "sqft_per_unit",
                            "year_built", "residential_units", "large_area_id"])
    b = b[b.residential_units > 0]
    b["band"] = lcm_utils.assign_sqft_band(b.sqft_per_unit, b.large_area_id,
                                           sqft_band_cuts)
    new = b[b.year_built > base_year]
    return {
        "new": new.groupby(["tract_id", "large_area_id", "building_type_id",
                            "band"]).residential_units.sum(),
        "existing": b[b.year_built <= base_year].groupby("tract_id").residential_units.sum(),
        "total": b.groupby("tract_id").residential_units.sum(),
    }


def _register_taz_change_col(b_to_taz, diff, var, suffix):
    """Register one TAZ-change building variable"""
    @orca.column("buildings", var + suffix)
    def func():
        return b_to_taz.map(diff[var]).fillna(0).astype(int)


@orca.step()
def update_taz_hlcm_trend(year, households, buildings):
    """Update taz_sim_trend_by_year for the year
    """
    base_year = orca.get_injectable("base_year")
    taz_sim_trend_by_year = orca.get_injectable('taz_sim_trend_by_year')

    # get current trend df
    df_cur = load_taz_vars_from_orca()

    # update taz_sim_trend_by_year
    taz_sim_trend_by_year[str(year)] = df_cur
    resume_state.save_taz_trend(year, df_cur)
    orca.add_injectable('taz_sim_trend_by_year', taz_sim_trend_by_year)

    # load building_id to zone_id mapping
    b_to_taz = buildings.to_frame(['zone_id']).zone_id

    for year_delta in (10, 5):
        cur_year = base_year if year <= base_year + year_delta else year
        cur_df = taz_sim_trend_by_year[str(cur_year)]
        # if the lagged base is missing, use a flat trend
        prev_df = taz_sim_trend_by_year.get(str(cur_year - year_delta), cur_df)
        diff = cur_df - prev_df

        # Experimental, disabled: artificially bump Dearborn (TAZ 420-472).
        # selected_taz_ids = [i for i in range(420, 473) if i in diff.index]
        # N = len(selected_taz_ids)
        # diff.loc[selected_taz_ids, 'hh_count'] += max(diff.loc[selected_taz_ids, 'hh_count'].sum() // 2, 1000) // N
        # diff.loc[selected_taz_ids, 'hh_pop'] += max(diff.loc[selected_taz_ids, 'hh_pop'].sum(), 2000) // N
        # diff.loc[selected_taz_ids, 'with_children'] += max(diff.loc[selected_taz_ids, 'with_children'].sum(), 2000) // N
        # diff.loc[selected_taz_ids, 'one_person_hh'] -= max(diff.loc[selected_taz_ids, 'one_person_hh'].sum() // 2, 1000) // N

        suffix = "_taz_%dyr_change" % year_delta
        for var in df_cur.columns:
            print("registering building variable", var + suffix)
            _register_taz_change_col(b_to_taz, diff, var, suffix)


@orca.step()
def diagnostic(parcels, buildings, jobs, households, nodes, iter_var):
    parcels = parcels.to_frame()
    buildings = buildings.to_frame()
    jobs = jobs.to_frame()
    households = households.to_frame()
    nodes = nodes.to_frame()
    import pdb

    pdb.set_trace()


def make_repm_func(model_name, yaml_file, dep_var):
    """
    Generator function for single-model REPMs (Lasso/YAML-based).
    Kept for reference, not used in production.
    """

    @orca.step(model_name)
    def func():
        buildings = orca.get_table("buildings")
        nodes_walk = orca.get_table("nodes_walk")
        print(yaml_file)
        return utils.hedonic_simulate(yaml_file, buildings, nodes_walk, dep_var)

    return func


def make_xgb_repm_func(model_name, xgb_model_dir, dep_var):
    """
    Generator function for XGBoost-based REPMs.

    Parameters
    ----------
    model_name : str
        Name of the model step (e.g., "res_repm381")
    xgb_model_dir : str
        Path to XGBoost model directory (e.g., "configs/repm_xgb")
    dep_var : str
        Target variable name ("sqft_price_res" or "sqft_price_nonres")
    """

    @orca.step(model_name)
    def func():
        from repm.city_effects import city_id_from_feature
        from repm.xgb_utils import load_repm_xgb_model

        buildings = orca.get_table("buildings")

        # Get year with fallback
        year = orca.get_injectable("year") if orca.is_injectable("year") else None

        # Load trained model
        model_wrapper = load_repm_xgb_model(model_name, model_dir=xgb_model_dir)

        # Get hedonic_id from model metadata for filtering
        hedonic_id = int(model_wrapper.metadata['hedonic_id'])

        # Get filter columns from metadata
        size_col = model_wrapper.metadata['size_col']
        price_col = model_wrapper.metadata['price_col']

        # Get all feature names needed by model
        feature_names = model_wrapper.feature_names
        city_feature_ids = {
            feature: city_id_from_feature(feature)
            for feature in feature_names
        }
        city_feature_ids = {
            feature: city_id for feature, city_id in city_feature_ids.items()
            if city_id is not None
        }

        # Load all needed columns from buildings table (with caching via utils)
        needed_cols = ['hedonic_id', size_col, price_col] + feature_names
        if city_feature_ids:
            needed_cols.append('city_id')
        needed_cols = list(set(needed_cols))
        buildings_df = utils.get_cached_buildings_df(buildings, needed_cols, year)

        # City fixed-effect features are stored in REPM metadata, rather than
        # as permanent building columns.  Recreate their one-hot values from
        # the stable building city ID before prediction.
        for feature, city_id in city_feature_ids.items():
            buildings_df[feature] = (buildings_df['city_id'] == city_id).astype(float)

        # Filter to this hedonic segment with valid space.
        # Do NOT filter on price_col — new buildings start at 0 and need pricing.
        filter_mask = (
            (buildings_df['hedonic_id'] == hedonic_id) &
            (buildings_df[size_col] > 0)
        )

        # Check for missing features and fill with 0
        missing_features = set(feature_names) - set(buildings_df.columns)
        if missing_features:
            print(f"  Warning: {len(missing_features)} missing features, filling with 0")
            for feat in missing_features:
                buildings_df[feat] = 0

        # Handle inf/nan values
        buildings_df = buildings_df.replace([np.inf, -np.inf], 0)
        buildings_df = buildings_df.fillna(0)

        # Select features in correct order for filtered buildings only
        X = buildings_df.loc[filter_mask, feature_names]

        if len(X) == 0:
            print(f"  {model_name}: No buildings match filter (hedonic_id={hedonic_id})")
            return pd.Series(dtype=float)

        # Make predictions (log-transformed prices)
        log_prices = model_wrapper.predict(X)

        # Inverse transform: expm1 is inverse of log1p
        prices = np.expm1(log_prices)

        # Create series for update (only for filtered buildings)
        building_indices = buildings_df.index[filter_mask]
        price_series = pd.Series(prices, index=building_indices)

        # Clamp values (same as old system)
        price_series = price_series.clip(lower=1, upper=700)

        # REPM is trained on base-year prices: inflate non-residential to the current
        # year with the REMI price index (residential is re-anchored in
        # real_estate_adjustment, which uses the same index)
        if dep_var == "sqft_price_nonres" and year is not None:
            ratios = remi_price_ratios(year)
            if ratios:
                la = buildings.large_area_id.reindex(price_series.index)
                price_series = price_series * la.map(ratios).fillna(1.0)

        # Store predictions for comparison (via utils)
        pred_key = 'res' if dep_var == 'sqft_price_res' else 'nonres'
        utils.add_xgb_prediction(pred_key, hedonic_id, price_series, model_name,
                                 model_wrapper.metadata['metrics']['r2_val'])

        # Update buildings table
        buildings.update_col_from_series(dep_var, price_series, cast=True)

        print(f"  {model_name}: Updated {len(price_series)} buildings (R²={model_wrapper.metadata['metrics']['r2_val']:.4f})")

        return price_series

    return func


@orca.step()
def repm_comparison_log():
    """
    Compare XGBoost vs Lasso predictions and log results.
    Calls the implementation in utils.py.
    """
    utils.repm_comparison_log()


# Register XGBoost REPM steps
repm_step_names = []
if not orca.is_injectable("xgb_repm_dir"):
    orca.add_injectable("xgb_repm_dir", "configs/repm_xgb")
xgb_repm_dir = orca.get_injectable("xgb_repm_dir")

# A stray space in the configured path silently cost run1506 17 hours on the
# stale in-repo models, so strip and say so rather than quietly repairing it.
_raw_repm_dir = xgb_repm_dir
xgb_repm_dir = str(xgb_repm_dir).strip()
if xgb_repm_dir != _raw_repm_dir:
    print("WARNING: xgb_repm_dir had surrounding whitespace, stripped: %r -> %r"
          % (_raw_repm_dir, xgb_repm_dir))
    orca.add_injectable("xgb_repm_dir", xgb_repm_dir)

# Use absolute path for checking existence. No fallback: an unreadable model
# directory is fatal, because substituting a different set changes every price.
xgb_model_full_path = os.path.abspath(xgb_repm_dir)
if not os.path.exists(xgb_model_full_path):
    raise RuntimeError(
        "xgb_repm_dir does not exist: %s (resolved from %r). Refusing to fall "
        "back to another model set -- fix the path." % (xgb_model_full_path, xgb_repm_dir)
    )
print("Loading XGBoost REPM models from", xgb_model_full_path)

if os.path.exists(xgb_model_full_path):
    for model_dir in sorted(os.listdir(xgb_model_full_path)):
        model_path = os.path.join(xgb_model_full_path, model_dir)

        # Skip non-directories and grid search files
        if not os.path.isdir(model_path):
            continue
        if model_dir.startswith('grid_search') or model_dir.startswith('.'):
            continue

        # Check for required metadata file
        metadata_path = os.path.join(model_path, "metadata.pkl")
        if not os.path.exists(metadata_path):
            print(f"Warning: Skipping {model_dir} - no metadata.pkl found")
            continue

        model_name = model_dir

        # Determine dep_var from model name
        if model_name.startswith("res"):
            dep_var = "sqft_price_res"
        elif model_name.startswith("nonres"):
            dep_var = "sqft_price_nonres"
        else:
            print(f"Warning: Unknown model type {model_name}, skipping")
            continue

        # Create step function - pass the parent directory, model_name is the subfolder
        make_xgb_repm_func(model_name, xgb_repm_dir, dep_var)
        repm_step_names.append(model_name)

    # Store model names
    orca.add_injectable("_xgb_repm_model_names", repm_step_names)
    orca.add_injectable("repm_step_names", repm_step_names)

    # Add comparison step after REPM models (disabled for speed)
    # repm_step_names.append("repm_comparison_log")

    if not repm_step_names:
        raise RuntimeError(
            "No XGBoost REPM models registered from %s -- the directory holds no "
            "res_*/nonres_* folders with a metadata.pkl." % xgb_model_full_path
        )

    print(f"Registered {len(repm_step_names)} XGBoost REPM models from "
          f"{xgb_model_full_path} (comparison step disabled)")
else:
    raise RuntimeError(
        "XGBoost REPM directory not found at %s" % xgb_model_full_path
    )


def remi_price_ratios(year):
    """Per-LA REMI price-level ratios for `year`, rebased to remi_base_year.

    The same index inflates construction costs (cost_shifter_callback), so prices and
    costs grow together. None if the year is outside the table. With remi_price_growth
    off every ratio is 1.0, so real_estate_adjustment holds LA averages at base level.
    """
    lpr = orca.get_table("remi_local_price_ratios").to_frame()
    base = orca.get_injectable("remi_base_year")
    if year not in lpr.index or base not in lpr.index:
        return None
    if not orca.get_injectable("remi_price_growth"):
        return {int(la): 1.0 for la in lpr.columns}
    r0 = lpr.loc[base]
    return {int(la): float(r / r0[la]) for la, r in lpr.loc[year].items()}


@orca.step()
def real_estate_adjustment(buildings, parcels, year):
    remi_base_year = orca.get_injectable("remi_base_year")
    if year < remi_base_year:
        return
    la_ratios = remi_price_ratios(year)
    if la_ratios is None:
        return

    # Capture LA-average base prices on first call; flag used below for one-time backfill
    first_call = not orca.is_injectable("remi_base_la_prices")
    if first_call:
        bd0 = buildings.to_frame(["large_area_id", "sqft_price_res", "residential_units"])
        base = (bd0[(bd0["sqft_price_res"] > 0) & (bd0["residential_units"] > 0)]
                .groupby("large_area_id")["sqft_price_res"].mean()
                .to_dict())
        orca.add_injectable("remi_base_la_prices", base)
        print(f"  [real_estate_adjustment] base LA prices captured at year {year}: "
              + str({la: f"${v:.1f}" for la, v in sorted(base.items())}))
        # Save the base in the run h5: a run resumed from this file reads it back
        # (assumptions.update_store_from_checkpoint). Without it the resume year
        # would become the base and re-anchor every price to that year's level.
        if orca.is_injectable("run_h5"):
            with pd.HDFStore(orca.get_injectable("run_h5"), "a") as st:
                st["remi_base_la_prices"] = pd.Series(base, name="sqft_price_res")

    base_la_prices = orca.get_injectable("remi_base_la_prices")
    bd = buildings.to_frame(["large_area_id", "sqft_price_res", "year_built",
                              "residential_units", "sqft_per_unit", "parcel_id",
                              "building_type_id"])
    # Housing only: REPM does not re-predict buildings without units, so a price
    # left on them would be scaled again every year and absorb the LA growth
    bd_pos = bd[(bd["sqft_price_res"] > 0) & (bd["residential_units"] > 0)]
    updated = bd_pos["sqft_price_res"].copy()
    new_build_idx = []

    # On the first call, treat every simulation-era build (year_built >= base_year+1) as a
    # new build so first-year (placement-year) events get nodes_walk neighborhood pricing
    # rather than being frozen as "existing" stock at REPM's zero-feature underprediction.
    sim_start = orca.get_injectable("base_year") + 1
    new_from = sim_start if first_call else year

    for la, ratio in la_ratios.items():
        base_avg = base_la_prices.get(la, 0.0)
        if base_avg <= 0:
            continue
        target_avg = base_avg * ratio

        mask_la    = bd_pos["large_area_id"] == la
        mask_exist = mask_la & (bd_pos["year_built"] < new_from)
        mask_new   = mask_la & (bd_pos["year_built"] >= new_from)

        # Scale existing buildings: anchor LA avg to income-ratio target
        exist_bldgs = bd_pos[mask_exist]
        if len(exist_bldgs) == 0:
            continue
        exist_avg = exist_bldgs["sqft_price_res"].mean()
        if exist_avg <= 0:
            continue
        scale = target_avg / exist_avg
        updated.loc[mask_exist] = (exist_bldgs["sqft_price_res"] * scale).clip(upper=1000)

        # New builds: use the same parcel-level price the feasibility pro-forma used
        # (nodes_walk["residential"] mapped through parcels.nodeid_walk), scaled to
        # current year. Falls back to exist_avg if walk node unavailable.
        if mask_new.any():
            new_bldgs = bd_pos[mask_new]
            nw_res = orca.get_table("nodes_walk")["residential"]
            pcl_node = parcels.to_frame(["nodeid_walk"])["nodeid_walk"]
            parcel_prices = new_bldgs["parcel_id"].map(pcl_node).map(nw_res)
            prices = (parcel_prices.fillna(exist_avg) * scale).clip(upper=1000)
            updated.loc[mask_new] = prices
            new_build_idx.extend(new_bldgs.index.tolist())

    buildings.update_col_from_series("sqft_price_res", updated, cast=True)

    # Backfill missing attributes (improvement_value=0, market_value=0, land_area=0).
    parcel_sqft = parcels.to_frame(["parcel_sqft"])["parcel_sqft"]

    if first_call:
        # One-time backfill for all pre-existing buildings missing assessed values
        bd_full = buildings.to_frame(["residential_units", "sqft_per_unit",
                                       "parcel_id", "improvement_value"])
        missing_idx = bd_full[
            (bd_full["improvement_value"] == 0) & (bd_full["residential_units"] > 0)
        ].index
        prices_for_missing = updated.reindex(missing_idx)
        valid = prices_for_missing[prices_for_missing > 0].index
        if len(valid) > 0:
            nb_pre = bd_full.loc[valid]
            total_val = (prices_for_missing.loc[valid]
                         * nb_pre["residential_units"].clip(lower=1)
                         * nb_pre["sqft_per_unit"].clip(lower=1))
            # market_value = price × units × sqft_per_unit (the base price is market_value / unit sqft,
            # dataset.py); improvement_value = 0.70 × market_value (building share of value)
            market_val = total_val.astype(int)
            buildings.update_col_from_series("market_value",      market_val, cast=True)
            buildings.update_col_from_series("improvement_value", (market_val * 0.70).astype(int), cast=True)
            land_area = nb_pre["parcel_id"].map(parcel_sqft).fillna(0).astype(int)
            buildings.update_col_from_series("land_area", land_area, cast=True)
            print(f"  [real_estate_adjustment] one-time backfill: {len(valid):,} buildings assessed at year {year}")

    if new_build_idx:
        nb = bd.loc[new_build_idx]
        total_val = (updated.loc[new_build_idx]
                     * nb["residential_units"].clip(lower=1)
                     * nb["sqft_per_unit"].clip(lower=1))
        market_val = total_val.astype(int)
        buildings.update_col_from_series("market_value",      market_val, cast=True)
        buildings.update_col_from_series("improvement_value", (market_val * 0.70).astype(int), cast=True)
        land_area = nb["parcel_id"].map(parcel_sqft).fillna(0).astype(int)
        buildings.update_col_from_series("land_area", land_area, cast=True)

    summary = {la: f"{r:.3f}x" for la, r in la_ratios.items() if la in base_la_prices}
    print(f"  [real_estate_adjustment] year={year} price ratios: {summary}"
          + (f"  new builds assessed: {len(new_build_idx)}" if new_build_idx else ""))

    sync_parcel_improvement_values()


@orca.step()
def households_relocation(households, annual_relocation_rates_for_households):
    relocation_rates = annual_relocation_rates_for_households.to_frame()
    relocation_rates = relocation_rates.rename(
        columns={"age_max": "age_of_head_max", "age_min": "age_of_head_min"}
    )
    # find_movers filters households on every column except the rate one, so drop
    # bookkeeping columns (e.g. probability_of_relocating_orig) households lack
    relocation_rates = relocation_rates.drop(
        columns=[c for c in relocation_rates.columns if c.endswith("_orig")])
    relocation_rates.probability_of_relocating *= 0.2
    reloc = relocation.RelocationModel(relocation_rates, "probability_of_relocating")
    _print_number_unplaced(households, "building_id")
    print("un-placing")
    hh = households.to_frame(households.local_columns)

    # block all event buildings and special buildings (sp_filter<0)
    bb = orca.get_table("buildings").to_frame(orca.get_table("buildings").local_columns)
    blocklst = bb.loc[bb.sp_filter < 0].index
    hh = hh.loc[~hh.building_id.isin(blocklst)]

    idx_reloc = reloc.find_movers(hh)
    households.update_col_from_series(
        "building_id", pd.Series(-1, index=idx_reloc), cast=True
    )
    _print_number_unplaced(households, "building_id")


@orca.step()
def jobs_relocation(jobs, annual_relocation_rates_for_jobs):
    relocation_rates = annual_relocation_rates_for_jobs.to_frame().reset_index()
    reloc = relocation.RelocationModel(relocation_rates, "job_relocation_probability")
    _print_number_unplaced(jobs, "building_id")
    print("un-placing")
    j = jobs.to_frame(jobs.local_columns)

    # block all event buildings and special buildings (sp_filter<0)
    bb = orca.get_table("buildings").to_frame(orca.get_table("buildings").local_columns)
    blocklst = bb.loc[bb.sp_filter < 0].index
    j = j.loc[~j.building_id.isin(blocklst)]

    idx_reloc = reloc.find_movers(j[j.home_based_status <= 0])
    jobs.update_col_from_series(
        "building_id", pd.Series(-1, index=idx_reloc), cast=True
    )
    _print_number_unplaced(jobs, "building_id")


# ---------------------------------------------------------------------------
# Zero-cell donor gap-filling for the household transition model
# ---------------------------------------------------------------------------
# A control row whose 8-dim category matches no household is silently skipped
# by urbansim's TabularTotalsTransition (its `if len(subset) == 0: continue`),
# so its households — and their population — never appear. The control-total
# script now emits nonzero rows for categories absent in the synthesized base
# year, so the simulation must be able to fill them.
#
# Strategy (mirrors the control-side fallback): for each empty control row,
# find the nearest donor by relaxing the least-structural dimensions, clone it,
# then OVERRIDE the relaxed attributes back to the control row's target bin
# (syncing person records). The donor lends only its retained attributes plus
# its person structure; every dropped dimension is restored to the target.
#
# Relax order = most expendable first. The FIRST dim dropped is synthesized in
# every filled cell (it sits in every non-empty prefix), so it must be the
# lowest-stakes attribute. age_of_head and persons are NEVER relaxed (they fix
# headship and population); large_area_id is never relaxed (same-LA donors only).
#
# Order rationale:
#   cars     - not an HLCM segment, no person edit -> drop first (synth everywhere)
#   workers  - recomputed from persons by workers_adjustment_model each year, so its value
#              here is downstream-reconciled -> cheap to synthesize, drop early
#   income   - HLCM segments on it, but the override samples WITHIN the target
#              income bin so the income segment is preserved regardless -> drop
#              after workers to better keep the income<->workers joint realism
#   race_id  - CONDITIONAL: only relaxed when the (LA, age, race) cell is empty
#              (a genuine demographic gap, e.g. LA 93/115 Black 18-24). For an
#              ordinary fine-combo gap the race is already correct and is never
#              relabeled.
#   children - HLCM segments on has_children AND it is the heaviest person
#              rewrite (re-aging members) -> drop late
#   persons  - last-resort catch-all: resize the donor household to the target
#              size (add/drop members). Only reached when no same-LA, same-age
#              household of any race/structure of that size exists at all. Keeps
#              age_of_head (the sole never-relaxed dim besides large_area), so a
#              same-age head is always retained; population stays correct because
#              the resized size matches the control row's persons bin.
# age_of_head and large_area_id are never relaxed.
# This generalises (and replaces) the hand-maintained step7_fix_zero_samples.
GAP_RELAX_ORDER = ["cars", "workers", "income", "race_id", "children", "persons"]
GAP_RELAX_COLS = {
    "income": ["income_min", "income_max"],
    "cars": ["cars_min", "cars_max"],
    "race_id": ["race_id"],
    "workers": ["workers_min", "workers_max"],
    "children": ["children_min", "children_max"],
    "persons": ["persons_min", "persons_max"],
}
GAP_DONORS_PER_CELL = 25   # distinct donors injected per empty cell, for variety
WORKING_AGE_MIN = 16


def _gap_rand_int(lo, hi, rng):
    """Random int in [lo, hi) where hi is the already-+1'd exclusive max
    (np.inf for open-ended bins, in which case lo is used)."""
    lo = int(lo)
    if not np.isfinite(hi):
        return lo
    hi = int(hi)
    return lo if hi <= lo + 1 else int(rng.integers(lo, hi))


def _gap_rand_income(lo, hi, rng):
    """Random income within the target quartile bin (open top bin -> 1.5x lo)."""
    lo = float(lo)
    if not np.isfinite(hi):
        return lo * 1.5 if lo > 0 else 1000.0
    return float(rng.uniform(lo, float(hi)))


def _gap_sync_workers(pers, target_workers):
    """Set exactly min(target, working-age members) members to worker=1."""
    cand = pers.index[pers["age"] >= WORKING_AGE_MIN]
    target = min(int(target_workers), len(cand))
    pers["worker"] = 0
    if target > 0:
        pers.loc[cand[:target], "worker"] = 1
    pers.loc[pers["worker"] == 0, "industry"] = 0
    return target


def _gap_sync_children(pers, target_children, rng):
    """Adjust ages of non-head members so own-children (<18) == target, holding
    total persons fixed. Head (relate==0) untouched. Heaviest edit (logged)."""
    age_dt = pers["age"].dtype
    non_head = pers.index[pers["relate"] != 0]
    n_child = min(int(target_children), len(non_head))
    child_idx = non_head[:n_child]
    adult_idx = non_head[n_child:]
    if len(child_idx):
        pers.loc[child_idx, "age"] = rng.integers(0, 18, size=len(child_idx)).astype(age_dt)
        pers.loc[child_idx, "worker"] = 0
    young = adult_idx[pers.loc[adult_idx, "age"] < 18]
    if len(young):
        pers.loc[young, "age"] = rng.integers(18, 65, size=len(young)).astype(age_dt)
    return n_child


def _gap_sync_persons(pers, target_persons, rng):
    """Resize a household's person rows to exactly target_persons, keeping the
    single head (relate==0). Drops random non-head members when shrinking, or
    clones existing members (marked non-head) when growing. member_id is
    renumbered. children/workers are re-synced by the caller afterwards."""
    target = int(target_persons)
    cur = len(pers)
    if cur != target:
        rs = int(rng.integers(0, 2**31))
        head = pers[pers["relate"] == 0]
        non_head = pers[pers["relate"] != 0]
        if cur > target:
            keep = max(target - len(head), 0)
            non_head = non_head.sample(min(keep, len(non_head)), random_state=rs) \
                if keep and len(non_head) else non_head.iloc[:0]
            pers = pd.concat([head, non_head])
        else:
            pool = non_head if len(non_head) else head
            add = pool.sample(target - cur, replace=True, random_state=rs).copy()
            add["relate"] = (pers["relate"].dtype.type(2))  # mark as non-head members
            pers = pd.concat([pers, add])
        # cloning with replacement duplicates index labels; reset to a unique
        # index so the downstream children/workers .loc edits are well-defined
        # (the caller reassigns final person_ids anyway).
        pers = pers.reset_index(drop=True)
    pers["member_id"] = np.arange(1, len(pers) + 1, dtype=pers["member_id"].dtype)
    return pers


GAP_RANGED_ATTRS = ["age_of_head", "persons", "children", "cars", "workers", "income"]


def _gap_category_presence(ct, hh):
    """Vectorised empty-cell detector. Bins every household once into its
    control-category key (race_id + the bin-min of each ranged attribute) and
    returns row_is_empty(row). Replaces a per-control-row filter_table scan of
    the full pool, which was ~half the transition step's runtime.

    Exactness guard: the binning is equivalent to filter_table only when each
    attribute's control bins tile contiguously ([min, max) with max == next
    min). The top bin's max may be finite (e.g. the finite persons subset ends
    at 10; the top income quartile is capped at the base-year max income) —
    values at/above it, below the lowest min, or NaN match no row, same as
    filter_table. If any attribute's bins do not tile, falls back to the exact
    per-row filter_table check.
    """
    edges, uppers = {}, {}
    for a in GAP_RANGED_ATTRS:
        pairs = (ct[[f"{a}_min", f"{a}_max"]].drop_duplicates()
                 .sort_values(f"{a}_min").to_numpy(dtype=float))
        mins, maxs = pairs[:, 0], pairs[:, 1]
        if not np.all(maxs[:-1] == mins[1:]):
            # non-contiguous bins -> exact (slow) fallback
            return lambda row: len(
                utils.filter_table(hh, row, ignore={"total_number_of_households"})
            ) == 0
        edges[a], uppers[a] = mins, maxs[-1]

    cols = {"race_id": hh["race_id"].to_numpy(dtype=float)}
    valid = np.ones(len(hh), dtype=bool)
    for a in GAP_RANGED_ATTRS:
        e = edges[a]
        vals = pd.to_numeric(hh[a], errors="coerce").to_numpy(dtype=float)
        pos = np.searchsorted(e, vals, side="right") - 1
        valid &= (pos >= 0) & ~np.isnan(vals) & (vals < uppers[a])
        cols[f"{a}_min"] = e[np.clip(pos, 0, len(e) - 1)]
    key_arr = np.column_stack([cols["race_id"]] + [cols[f"{a}_min"] for a in GAP_RANGED_ATTRS])
    present = set(map(tuple, key_arr[valid]))

    def row_is_empty(row):
        key = (float(row["race_id"]),) + tuple(float(row[f"{a}_min"]) for a in GAP_RANGED_ATTRS)
        return key not in present

    return row_is_empty


def fill_control_gaps(
    ct, hh, p, iter_var, seed=0, local_seed_hh=None,
    regional_seed_hh=None, seed_persons=None,
):
    """Inject donors for empty *current-year* control rows.

    Exact base-year seed donors are used first: the target large area, then the
    rest of the region.  Only cells with no current-year household donor reach
    this function, so seed households never enter the normal transition pool.
    """
    rng = np.random.default_rng(seed)
    la = int(hh["large_area_id"].iloc[0]) if "large_area_id" in hh.columns and len(hh) else -1
    next_hid = int(hh.index.max()) + 1
    next_pid = int(p.index.max()) + 1

    row_is_empty = _gap_category_presence(ct, hh)

    hh_records, hh_ids, p_chunks, diags = [], [], [], []

    for ridx, row in ct.iterrows():
        if row["total_number_of_households"] <= 0:
            continue
        if not row_is_empty(row):
            continue  # already fillable

        # Relax race only for a genuine demographic gap: the whole
        # (LA, age_of_head, race) cell empty. For a populated cell the race is
        # already correct and must not be relabeled.
        race_cell_empty = len(hh[
            (hh["race_id"] == row["race_id"])
            & (hh["age_of_head"] >= row["age_of_head_min"])
            & (hh["age_of_head"] < row["age_of_head_max"])
        ]) == 0

        donor_source, donors = None, None
        if local_seed_hh is not None:
            cand = utils.filter_table(
                local_seed_hh, row, ignore={"total_number_of_households"}
            )
            if len(cand) > 0:
                donors, donor_source = cand, "LOCAL_BASE_SEED"
        if donors is None and regional_seed_hh is not None:
            cand = utils.filter_table(
                regional_seed_hh, row,
                ignore={"large_area_id", "total_number_of_households"},
            )
            if len(cand) > 0:
                donors, donor_source = cand, "REGIONAL_BASE_SEED"

        dropped, ignore = [], {"total_number_of_households"}
        if donors is None:
            for attr in GAP_RELAX_ORDER:
                if attr == "race_id" and not race_cell_empty:
                    continue  # don't relabel race for a populated (LA, age, race) cell
                dropped.append(attr)
                ignore |= set(GAP_RELAX_COLS[attr])
                cand = utils.filter_table(hh, row, ignore=ignore)
                if len(cand) > 0:
                    donors, donor_source = cand, "+".join(dropped)
                    break

        if donors is None or len(donors) == 0:
            # Empty even after relaxing every dim except large_area and
            # age_of_head -> no same-LA household of this head-age exists at all
            # (would need a cross-LA donor or relaxing age). Surfaced below.
            cat = {c: row[c] for c in
                   ["race_id", "age_of_head_min", "age_of_head_max",
                    "persons_min", "persons_max"] if c in row}
            diags.append({"row": ridx, "rung": "NO_DONOR", "cat": cat,
                          "target": int(row["total_number_of_households"]), "donors": 0})
            continue

        k = min(GAP_DONORS_PER_CELL, len(donors), int(row["total_number_of_households"]))
        donor_sample = donors.sample(k, random_state=int(rng.integers(0, 2**31)))

        for old_hid, donor in donor_sample.iterrows():
            clone = donor.to_dict()
            # The clone's attributes no longer match its donor's seed, so relabel it
            # -(seed + 1): workers_adjustment_model then never swaps it back to the
            # donor's attributes, and exports decode the donor as -(seed_id + 1).
            # A donor that is itself a clone is already negative; keep it as is.
            if donor_source in {"LOCAL_BASE_SEED", "REGIONAL_BASE_SEED"}:
                clone["large_area_id"] = la
                clone["seed_id"] = -(int(old_hid) + 1)
                dp = seed_persons[seed_persons["seed_id"] == old_hid].copy()
                dp = dp.drop(columns=["seed_id"], errors="ignore")
            else:
                if clone["seed_id"] >= 0:
                    clone["seed_id"] = -(int(clone["seed_id"]) + 1)
                dp = p[p["household_id"] == old_hid].copy()

            if "income" in dropped:
                clone["income"] = _gap_rand_income(row["income_min"], row["income_max"], rng)
            if "cars" in dropped:
                clone["cars"] = _gap_rand_int(row["cars_min"], row["cars_max"], rng)
            if "race_id" in dropped:
                clone["race_id"] = int(row["race_id"])
                dp["race_id"] = int(row["race_id"])
            # persons resize first (changes the member set), then children
            # before workers: re-age members, then assign worker flags over the
            # final working-age set. The persons table is the source of truth for
            # whichever count was edited, so the two stay consistent (and survive
            # workers_adjustment_model, which recomputes workers from persons). Counts NOT dropped
            # keep the donor's matching value.
            if "persons" in dropped:
                dp = _gap_sync_persons(
                    dp, _gap_rand_int(row["persons_min"], row["persons_max"], rng), rng)
                clone["persons"] = int(len(dp))
            if "children" in dropped:
                _gap_sync_children(
                    dp, _gap_rand_int(row["children_min"], row["children_max"], rng), rng)
                n_child = int((dp["age"] < 18).sum())
                clone["children"] = n_child
                if "noc" in clone:
                    clone["noc"] = n_child
            if "workers" in dropped:
                _gap_sync_workers(
                    dp, _gap_rand_int(row["workers_min"], row["workers_max"], rng))
                clone["workers"] = int(dp["worker"].sum())

            clone["building_id"] = -1
            new_hid = next_hid
            next_hid += 1
            dp["household_id"] = new_hid
            dp.index = range(next_pid, next_pid + len(dp))
            dp.index.name = "person_id"
            next_pid += len(dp)
            hh_records.append(clone)
            hh_ids.append(new_hid)
            p_chunks.append(dp)

        diags.append({"row": ridx, "rung": donor_source,
                      "target": int(row["total_number_of_households"]), "donors": k})

    if hh_records:
        add_hh = pd.DataFrame(hh_records, index=pd.Index(hh_ids, name=hh.index.name))
        add_hh = add_hh[hh.columns].astype(hh.dtypes.to_dict())
        add_p = pd.concat(p_chunks).astype(p.dtypes.to_dict())
        hh = pd.concat([hh, add_hh])
        p = pd.concat([p, add_p])

    filled = [d for d in diags if d["rung"] != "NO_DONOR"]
    nodonor = [d for d in diags if d["rung"] == "NO_DONOR"]
    if filled or nodonor:
        rungs = {}
        for d in filled:
            rungs[d["rung"]] = rungs.get(d["rung"], 0) + 1
        resid_hh = sum(d["target"] for d in nodonor)
        print(f"[gap-fill] LA {la} yr {iter_var}: filled {len(filled)} empty control "
              f"cell(s), injected {sum(d['donors'] for d in filled)} donor(s); "
              f"rungs {rungs}; unfillable {len(nodonor)} cell(s) / {resid_hh} hh")
        for d in nodonor:
            print(f"[gap-fill]   NO DONOR (target {d['target']} hh): {d['cat']}")
    return hh, p, diags


def presses_trans(xxx_todo_changeme1):
    (ct, hh, p, target, iter_var, la_seed, local_seed_hh,
     regional_seed_hh, seed_persons) = xxx_todo_changeme1
    # Seed this worker's global NumPy RNG from the per-(large_area, year) seed
    # derived in the parent (see households_transition). The UrbanSim core
    # transition draws from the global RNG, so seeding it here makes each LA's
    # result depend only on its own seed + data — reproducible regardless of
    # which pool worker runs it or in what order (fixes the fork-RNG problem),
    # and independent across large areas. A retry of this task re-seeds, so it
    # reproduces the same draw rather than diverging.
    np.random.seed(la_seed)
    ct_finite = ct[ct.persons_max <= 100]
    ct_inf = ct[ct.persons_max > 100]
    # Stage donors only for this year's empty cells.  Earlier code passed all
    # forecast years here, which needlessly made future control cells candidates
    # in the current transition.
    ct_finite_year = ct_finite.loc[[iter_var]] if iter_var in ct_finite.index else ct_finite.iloc[0:0]
    hh, p = fill_control_gaps(
        ct_finite_year, hh, p, iter_var, seed=la_seed,
        local_seed_hh=local_seed_hh, regional_seed_hh=regional_seed_hh,
        seed_persons=seed_persons,
    )[:2]
    tran = transition.TabularTotalsTransition(ct_finite, "total_number_of_households")
    model = transition.TransitionModel(tran)
    new, added_hh_idx, new_linked = model.transition(
        hh, iter_var, linked_tables={"linked": (p, "household_id")}
    )
    new.loc[added_hh_idx, "building_id"] = -1
    pers = new_linked["linked"]
    pers = pers[pers.household_id.isin(new.index)]
    new.index.name = "household_id"
    pers.index.name = "person_id"
    out = [[new, pers]]
    target -= len(pers)

    # Unlike the finite cells above, the open-ended 10+ bin is NOT gap-filled:
    # the loop below realises it only by cloning existing 10+ households, so a
    # cell with a positive target but no matching donor produces zero households
    # and is silently skipped. This is intentional for now (synthesizing a
    # household size for an open-ended bin needs a chosen cap) but should be
    # visible. Log any such cell; see the model wiki transition todo for the
    # fuller fix options.
    la = int(hh["large_area_id"].iloc[0]) if "large_area_id" in hh.columns and len(hh) else -1
    # a large area can have no open-ended 10+ control cells at all (LA 147 in the
    # 2055 controls, which also has no 10+ households); nothing to realise here,
    # and both the lookups and the transition below would raise on the empty frame
    if iter_var not in ct_inf.index:
        print(f"[households_transition] LA {la} yr {iter_var}: no open-ended 10+ "
              f"control cells, skipping the 10+ bin")
        out.append((hh.loc[[]], p.loc[[]]))
        return out
    # Make sure it's a DataFrame (not a Series) 
    for _, r in ct_inf.loc[[iter_var]].iterrows():
        if r["total_number_of_households"] <= 0:
            continue
        if utils.filter_table(hh, r, ignore={"total_number_of_households"}).shape[0] == 0:
            cat = {c: r[c] for c in
                   ["race_id", "age_of_head_min", "age_of_head_max",
                    "persons_min", "persons_max"] if c in r}
            print(f"[gap-fill] LA {la} yr {iter_var}: open-ended 10+ control cell "
                  f"has no donor household (target "
                  f"{int(r['total_number_of_households'])} hh, not synthesized): {cat}")

    best_qal = np.inf
    best = []
    for _ in range(3):
        # if there is no HH to transition for ct_inf, break
        if (
            sum(
                [
                    utils.filter_table(
                        hh, r, ignore={"total_number_of_households"}
                    ).shape[0]
                    for _, r in ct_inf.loc[[iter_var]].iterrows()
                ]
            )
            == 0
        ):
            # add empty hh and persons dh
            new = hh.loc[[]]
            pers = p.loc[[]]
            best = (new, pers)
            break
        tran = transition.TabularTotalsTransition(ct_inf, "total_number_of_households")
        model = transition.TransitionModel(tran)
        new, added_hh_idx, new_linked = model.transition(
            hh, iter_var, linked_tables={"linked": (p, "household_id")}
        )
        new.loc[added_hh_idx, "building_id"] = -1
        pers = new_linked["linked"]
        pers = pers[pers.household_id.isin(new.index)]
        qal = abs(target - len(pers))
        if qal < best_qal:
            new.index.name = "household_id"
            pers.index.name = "person_id"
            best = (new, pers)
            best_qal = qal
    out.append(best)
    return out


# Errors worth retrying inside a pool worker — transient resource/IO blips.
# Everything else (logic/data bugs) is deterministic: retrying with identical
# inputs only fails again, so it is re-raised immediately with its real traceback.
_RETRYABLE_WORKER_ERRORS = (OSError, MemoryError)


def _retry_wrapper(args, max_retries=3):
    """Run presses_trans in a pool worker. Retries only transient errors and
    surfaces real bugs immediately with the full traceback. Must stay at module
    level to be picklable for pool.map."""
    import traceback
    for attempt in range(1, max_retries + 1):
        try:
            return presses_trans(args)
        except _RETRYABLE_WORKER_ERRORS:
            print(f"[households_transition] transient worker failure "
                  f"(attempt {attempt}/{max_retries}):\n{traceback.format_exc()}")
            if attempt == max_retries:
                raise  # re-raise the original error, traceback intact
        except Exception:
            # deterministic failure — retrying won't help; fail fast and loud
            print("[households_transition] worker failed (not retrying):\n"
                  + traceback.format_exc())
            raise


def _downcast_ints(df):
    """ Reduce df memory usage without loss"""
    for col in df.columns:
        if pd.api.types.is_integer_dtype(df[col].dtype):
            df[col] = pd.to_numeric(df[col], downcast="signed")
    return df


def _resolve_hh_pop_target():
    """Resolve the household-population target table used to size the open-ended
    10+-person bin in households_transition.

    Prefers `remi_hh_pop` — household population (TOTAL population minus group
    quarters), the correct quantity. Falls back to the legacy `remi_pop_total`
    (TOTAL population, including group quarters) only while the
    `allow_total_pop_fallback` injectable is true (the default). TOTAL population
    over-states the household-person target by each large area's GQ population,
    which biases 10+-person household sizes upward; set
    `allow_total_pop_fallback = False` once the model input provides
    `remi_hh_pop`, so a wrong (total-pop) file can never silently feed the model.
    """
    if orca.is_table("remi_hh_pop"):
        return orca.get_table("remi_hh_pop")

    allow = (orca.get_injectable("allow_total_pop_fallback")
             if orca.is_injectable("allow_total_pop_fallback") else True)
    if orca.is_table("remi_pop_total"):
        if not allow:
            raise RuntimeError(
                "households_transition: 'remi_hh_pop' not found and "
                "allow_total_pop_fallback is False. The legacy 'remi_pop_total' "
                "holds TOTAL population (incl. group quarters), which over-sizes "
                "10+-person households. Regenerate the model input with a "
                "'remi_hh_pop' table (household population = total - GQ)."
            )
        print("WARNING households_transition: 'remi_hh_pop' not found — falling "
              "back to legacy 'remi_pop_total' (TOTAL population incl. group "
              "quarters). This over-sizes 10+-person households. Provide "
              "'remi_hh_pop' and set allow_total_pop_fallback=False.")
        return orca.get_table("remi_pop_total")

    raise RuntimeError(
        "households_transition: neither 'remi_hh_pop' nor 'remi_pop_total' is "
        "available for the household-population target."
    )


def _assert_control_coverage(region_hh, region_ct, iter_var):
    """P2 guard: flag any current household that matches no control category.

    UrbanSim's TabularTotalsTransition builds its output as the concatenation of
    the per-control-row segments, so a household that falls in *no* control
    category is silently dropped from the table — its population quietly lost.
    Full coverage is an emergent property of how the control totals are built,
    not something the code enforces; a base-year refresh or a control-bin change
    could start dropping households with no signal. This makes it visible.

    Warns by default; set the `require_full_control_coverage` injectable to raise.
    Cheap (vectorised bin + merge), runs once per year.
    """
    ranged = ["age_of_head", "persons", "children", "cars", "workers", "income"]
    ct = region_ct
    if getattr(ct.index, "name", None) == "year" and iter_var in ct.index:
        ct = ct.loc[[iter_var]]
    key_cols = ["large_area_id", "race_id"] + [f"{a}_min" for a in ranged]
    ctrl_keys = ct[key_cols].drop_duplicates()

    # bin each household to its control-category identity (exact LA + race, plus
    # the bin-min each ranged attribute falls into) and look it up in the controls
    binned = {
        "large_area_id": region_hh["large_area_id"].to_numpy(),
        "race_id": region_hh["race_id"].to_numpy(),
    }
    above = np.zeros(len(region_hh), dtype=bool)
    for a in ranged:
        edges = np.sort(ct[f"{a}_min"].unique())
        vals = pd.to_numeric(region_hh[a], errors="coerce").fillna(edges[0])
        vals = vals.clip(lower=edges[0]).to_numpy()
        binned[f"{a}_min"] = edges[np.searchsorted(edges, vals, side="right") - 1]
        # A value at/above the highest bin's _max is snapped into the top bin by
        # the lower-bound search above, so the key merge alone would call it
        # "covered". Flag it as unmatched too, mirroring _gap_category_presence's
        # `vals < uppers[a]` validity test. Open-ended top bins carry _max == inf
        # here (households_transition replaced -1 with inf before this guard), so
        # this never false-positives on them; it only catches a future finite
        # top bin with households above it.
        above |= vals >= float(ct[f"{a}_max"].max())
    hh_keys = pd.DataFrame(binned, index=region_hh.index)

    merged = hh_keys.merge(ctrl_keys.assign(_ok=1), on=key_cols, how="left")
    unmatched = merged["_ok"].isna().to_numpy() | above
    n = int(unmatched.sum())
    if n == 0:
        return
    by_la = region_hh.loc[unmatched].groupby("large_area_id").size().to_dict()
    msg = (f"households_transition: {n} of {len(region_hh)} households match no "
           f"control category for {iter_var} and would be silently dropped by the "
           f"transition (by large area: {by_la}). Check control-total coverage "
           f"against the households table.")
    strict = (orca.get_injectable("require_full_control_coverage")
              if orca.is_injectable("require_full_control_coverage") else False)
    if strict:
        raise RuntimeError(msg)
    print("WARNING " + msg)


def _resolve_hh_pop_target():
    """Resolve the household-population target table used to size the open-ended
    10+-person bin in households_transition.

    Prefers `remi_hh_pop` — household population (TOTAL population minus group
    quarters), the correct quantity. Falls back to the legacy `remi_pop_total`
    (TOTAL population, including group quarters) only while the
    `allow_total_pop_fallback` injectable is true (the default). TOTAL population
    over-states the household-person target by each large area's GQ population,
    which biases 10+-person household sizes upward; set
    `allow_total_pop_fallback = False` once the model input provides
    `remi_hh_pop`, so a wrong (total-pop) file can never silently feed the model.
    """
    if orca.is_table("remi_hh_pop"):
        return orca.get_table("remi_hh_pop")

    allow = (orca.get_injectable("allow_total_pop_fallback")
             if orca.is_injectable("allow_total_pop_fallback") else True)
    if orca.is_table("remi_pop_total"):
        if not allow:
            raise RuntimeError(
                "households_transition: 'remi_hh_pop' not found and "
                "allow_total_pop_fallback is False. The legacy 'remi_pop_total' "
                "holds TOTAL population (incl. group quarters), which over-sizes "
                "10+-person households. Regenerate the model input with a "
                "'remi_hh_pop' table (household population = total - GQ)."
            )
        print("WARNING households_transition: 'remi_hh_pop' not found — falling "
              "back to legacy 'remi_pop_total' (TOTAL population incl. group "
              "quarters). This over-sizes 10+-person households. Provide "
              "'remi_hh_pop' and set allow_total_pop_fallback=False.")
        return orca.get_table("remi_pop_total")

    raise RuntimeError(
        "households_transition: neither 'remi_hh_pop' nor 'remi_pop_total' is "
        "available for the household-population target."
    )


@orca.step()
def households_transition(
    households, persons, annual_household_control_totals, hh_seeds, p_seeds,
    iter_var,
):
    region_ct = annual_household_control_totals.to_frame()
    max_cols = region_ct.columns[region_ct.columns.str.endswith("_max")]
    region_ct[max_cols] = region_ct[max_cols].replace(-1, np.inf)
    region_ct[max_cols] += 1
    region_hh = households.to_frame(households.local_columns + ["large_area_id"])
    region_hh.index = region_hh.index.astype(int)
    _downcast_ints(region_hh)

    # Placed households by city before transition churn. residential_developer
    # starts from these counts: households added below stay unplaced until HLCM.
    hh_city = households.city_id
    orca.add_injectable(
        "hh_by_city_pre_transition",
        (iter_var, hh_city[hh_city.notna()].astype(int).value_counts()),
    )

    region_p = persons.to_frame(persons.local_columns)
    region_p.index = region_p.index.astype(int)
    _downcast_ints(region_p)
    seed_hh = hh_seeds.to_frame()
    seed_persons = p_seeds.to_frame().reset_index()

    # P2 guard: warn (or raise) if any household matches no control category and
    # would be silently dropped by the totals transition (see function docstring).
    _assert_control_coverage(region_hh, region_ct, iter_var)

    # NOTE (2026-06): the blanket donor injections that used to live here —
    # appending the full hh_seeds/p_seeds set (issue #56) and the previous
    # year's LPR-changed households — were removed. They guaranteed donor
    # availability by flooding the pool (~64k seed households/year), which the
    # totals transition offset by randomly removing real, placed households
    # (hidden churn + drift toward base-year composition). fill_control_gaps
    # (called in presses_trans) now guarantees donor availability surgically,
    # injecting donors only for control cells that would otherwise be empty.
    # Validated: zero unfilled control cells across all large areas without
    # the blanket appends. hh_seeds/p_seeds tables themselves are still
    # maintained by cache_hh_seeds for the labor-participation swaps.

    region_target = _resolve_hh_pop_target().to_frame()

    def cut_to_la(xxx_todo_changeme):
        (large_area_id, hh) = xxx_todo_changeme
        p = region_p[region_p.household_id.isin(hh.index)]
        target = int(region_target.loc[large_area_id, str(iter_var)])
        ct = region_ct[region_ct.large_area_id == large_area_id]
        del ct["large_area_id"]
        # Per-(large_area, year) seed derived in the parent (where the run-level
        # random_seed injectable is available) and passed into the pool worker,
        # which seeds its global RNG with it. Concrete int so the worker needs
        # no orca access.
        la_seed = int(utils.get_rng("households_transition", iter_var, large_area_id)
                      .integers(0, 2**32))
        local_seed_hh = seed_hh[seed_hh["large_area_id"] == large_area_id]
        return (
            ct, hh, p, target, iter_var, la_seed, local_seed_hh, seed_hh,
            seed_persons,
        )

    arg_per_la = list(map(cut_to_la, region_hh.groupby("large_area_id")))
    del cut_to_la

    # Worker count, set here like the old `Pool(2)`.
    #   <= 1  -> run in-process, sequentially (default). No fork, so the workers
    #           cannot copy-on-write-fault the whole ~50 GB sim address space, and
    #           nothing is pickled to/from a child. This is what keeps late years
    #           (~2030+) under the memory ceiling; parallelism here only ever cost
    #           memory we don't have.
    #   >  1  -> fork a Pool(n) as before, trading memory for wall time.
    n_workers = 1
    if n_workers > 1:
        pool = Pool(n_workers)
        try:
            cunks_per_la = pool.map(_retry_wrapper, arg_per_la)
        except Exception as e:
            print(f"Pool execution failed: {e}")
            pool.terminate()
            raise
        finally:
            pool.close()
            pool.join()
        out = reduce(operator.concat, cunks_per_la)
        del cunks_per_la
    else:
        # Sequential: process one large area at a time, releasing each LA's input
        # slice the moment its result is produced so only one LA is resident at a
        # peak instead of the whole region duplicated across forked workers.
        out = []
        for i in range(len(arg_per_la) - 1, -1, -1):
            out = _retry_wrapper(arg_per_la[i]) + out
            arg_per_la[i] = None
    # out holds references to the per-LA result frames; the list container and the
    # per-LA input copies are no longer needed. Free them before the concat/merge
    # build-out below, which itself allocates several more copies.
    del arg_per_la
    gc.collect()

    # fix indexes
    hhidmax = region_hh.index.values.max() + 1
    pidmax = region_p.index.values.max() + 1
    # region_hh / region_p are not referenced past this point (the closure that
    # captured region_p already ran during arg_per_la construction). Free the two
    # full-region copies before the merge build-out.
    del region_hh, region_p
    gc.collect()

    ## create {old_hh_id => new_hh_id} mapping
    hh_id_mapping = [x[0]["building_id"] for x in out]
    # list of number of hh added for each df in the hh_id_mapping
    hh_new_added = [(x == -1).sum() for x in hh_id_mapping]
    # cumulative sum for hh_new_added, add 0 at front
    hh_new_added_cumsum = [0] + list(np.cumsum(hh_new_added))
    for i, hhmap in enumerate(hh_id_mapping):
        ## create seperate mapping for each df in the list
        hhmap = hhmap.reset_index()
        hhmap["household_id_old"] = hhmap["household_id"]
        # assign hh_id to those newly added
        if hh_new_added_cumsum[i + 1] > hh_new_added_cumsum[i]:
            hhmap.loc[hhmap["building_id"] == -1, "household_id"] = list(
                range(
                    hhidmax + hh_new_added_cumsum[i], hhidmax + hh_new_added_cumsum[i + 1]
                )
            )
        hh_id_mapping[i] = hhmap[["household_id_old", "household_id"]].set_index(
            "household_id_old"
        )

    ## hh df
    # merge with hh_id mapping and concat all hh dfs and reset their index
    out_hh = pd.concat(
        [
            pd.merge(
                x[0].reset_index(),
                hh_id_mapping[i],
                left_on="household_id",
                right_index=True,
            )
            for i, x in enumerate(out)
        ],
        verify_integrity=True,
        ignore_index=True,
        copy=False,
    )
    # sort
    out_hh = out_hh.sort_values(by="household_id")
    # set index to hh_id
    out_hh = out_hh.set_index("household_id_y")
    out_hh = out_hh[households.local_columns]
    out_hh.index.name = "household_id"
    ## persons df
    # merge with hh_id mapping and concat and reset their index
    out_person = pd.concat(
        [
            pd.merge(
                x[1].reset_index(),
                hh_id_mapping[i],
                left_on="household_id",
                right_index=True,
            )
            for i, x in enumerate(out)
        ],
        verify_integrity=True,
        ignore_index=True,
        copy=False,
    )
    new_p = (out_person.household_id_x != out_person.household_id_y).sum()
    out_person.loc[
        out_person.household_id_x != out_person.household_id_y, "person_id"
    ] = list(range(pidmax, pidmax + new_p))
    out_person["household_id"] = out_person["household_id_y"]
    out_person = out_person.set_index("person_id")

    orca.add_table("households", out_hh[households.local_columns])
    orca.add_table("persons", out_person[persons.local_columns])

def _swap_key_arrays(hh, p, hh_id_col, bins, include_member_counts=True):
    """Worker-swap composition keys, one int16 row per household in `hh` order.

    Row layout: [persons, race_id, aoh_bin, children | members per age bin |
    workers per age bin]. Member/worker counts come from the person rows, linked to
    `hh.index` through `p[hh_id_col]`; `bins` are the age_bin labels.
    """
    rows = hh.index.get_indexer(p[hh_id_col])
    cols = pd.Index(bins).get_indexer(p["age_bin"])
    ok = (rows >= 0) & (cols >= 0)
    rows, cols = rows[ok], cols[ok]
    mem = np.zeros((len(hh), len(bins)), dtype=np.int16)
    np.add.at(mem, (rows, cols), 1)
    wrk = np.zeros_like(mem)
    np.add.at(wrk, (rows, cols), p["worker"].to_numpy()[ok].astype(np.int16))
    comp = np.column_stack(
        [hh.persons, hh.race_id, hh.aoh_bin.astype(int), hh.children]
    ).astype(np.int16)
    parts = [comp]
    if include_member_counts:
        parts.append(mem)
    parts.append(wrk)
    return np.ascontiguousarray(np.hstack(parts))


def _seed_swap_index(seed_keys, seed_inc_qt, seed_ids):
    """{composition key bytes: [(inc_qt, seed_id), ...] sorted} over the seeds."""
    index = defaultdict(list)
    for k, q, s in zip(map(bytes, seed_keys), seed_inc_qt, seed_ids):
        index[k].append((int(q), int(s)))
    for v in index.values():
        v.sort()
    return index


def _swap_targets(keys, inc_qt, col, step, seed_index):
    """Swap target seed per household, or -1 if none.

    A target has the household's exact composition key except one worker more
    (step=1) or fewer (step=-1) in key column `col`. Adds take the lowest income
    quartile >= the household's; drops prefer <= it, then the closest; ties go to
    the lowest seed_id, so the result is deterministic.
    """
    shifted = keys.copy()
    shifted[:, col] += step
    out = np.full(len(keys), -1, dtype=np.int64)
    for i, (k, q) in enumerate(zip(map(bytes, shifted), inc_qt)):
        cands = seed_index.get(k)
        if not cands:
            continue
        if step > 0:
            cands = [c for c in cands if c[0] >= q]
            if cands:
                out[i] = cands[0][1]
        else:
            out[i] = min(cands, key=lambda c: (c[0] > q, abs(c[0] - q), c[1]))[1]
    return out


@orca.step()
def cache_hh_seeds(households, persons, iter_var):
    first_sim_year = orca.get_injectable("base_year") + 1
    # run if hh_seeds not found
    if iter_var != first_sim_year and orca.is_table("hh_seeds"):
        print('skipping cache_hh_seeds for forecast year')
        return

    # if resume running from forecast year
    if iter_var != first_sim_year and not orca.is_table("hh_seeds"):
        input_hdf = pd.HDFStore(orca.get_injectable("input_hdf_path"), 'r')
        parcels = input_hdf['parcels']
        b = input_hdf['buildings']
        b = b.join(parcels[['large_area_id']], on='parcel_id')
        hh = input_hdf['households']
        hh = hh.join(b[['large_area_id']], on='building_id')
        p = input_hdf['persons']
        p = p.join(hh[['large_area_id']], on='household_id')
        input_hdf.close()
    else:
        hh = households.to_frame(households.local_columns + ["large_area_id"])
        p = persons.to_frame(persons.local_columns + ["large_area_id"])

    # caching hh and persons seeds at the start of the model run
    hh["target_workers"] = 0
    hh['inc_qt'] = pd.qcut(hh.income, 4, labels=[1, 2, 3, 4])
    hh['aoh_bin'] = pd.cut(hh.age_of_head, [-1, 4, 17, 24, 34, 64, 200], labels=[1, 2, 3, 4, 5, 6])
    # generate age bins
    age_bin = [-1, 15, 19, 21, 24, 29, 34, 44, 54, 59, 61, 64, 69, 74, 199]
    age_bin_labels = [0,16,20,22,25,30,35,45,55,60,62,65,70,75,200]
    p['age_bin'] = pd.cut(p.age, age_bin, labels=age_bin_labels[:-1])
    p['age_bin'] = p['age_bin'].fillna(0).astype(int)
    p = p.join(hh.seed_id, on='household_id')
    
    hh_seeds = hh.groupby('seed_id').first()
    p_seeds = p.groupby(['seed_id', 'member_id']).first()
    print('running cache_hh_seeds for base year')
    orca.add_table('hh_seeds', hh_seeds)
    orca.add_table('p_seeds', p_seeds)

@orca.step()
def workers_adjustment_model(households, persons, hh_seeds, p_seeds, iter_var,
                             employed_workers_rate):
    """Adjust household/person worker counts to employed-worker rate targets.

    For each large area and age band, compares the current number of employed
    workers against the target implied by the `employed_workers_rate` table and
    closes the gap by swapping households with a counterpart seed household
    that has one more (or one fewer) worker and matched persons / race /
    age-bin / children. Controlled response preserves the receiving household's
    location, tenure, structure, and person attributes; it updates one eligible
    person worker flag plus household income and cars from the matched seed.

    Formerly named `fix_lpr`; renamed 2026-06. Note the rates are employed-
    worker rates (employment), not labor-force participation rates.
    """
    from numpy.random import choice

    hh = households.to_frame(households.local_columns + ["large_area_id"])
    hh_seeds = hh_seeds.to_frame()
    p_seeds = p_seeds.to_frame()
    hh["target_workers"] = 0
    hh['inc_qt'] = pd.qcut(hh.income, 4, labels=[1, 2, 3, 4])
    hh['aoh_bin'] = pd.cut(hh.age_of_head, [-1, 4, 17, 24, 34, 64, 200], labels=[1, 2, 3, 4, 5, 6])
    # generate age bins
    age_bin = [-1, 15, 19, 21, 24, 29, 34, 44, 54, 59, 61, 64, 69, 74, 199]
    age_bin_labels = [0,16,20,22,25,30,35,45,55,60,62,65,70,75,200]
    p = persons.to_frame(persons.local_columns + ["large_area_id"])
    p['age_bin'] = pd.cut(p.age, age_bin, labels=age_bin_labels[:-1])
    p['age_bin'] = p['age_bin'].fillna(0).astype(int)

    p = p.join(hh.seed_id, on='household_id')
    lpr = employed_workers_rate.to_frame(["age_min", "age_max", str(iter_var)])

    # Swap targets are matched on each household's OWN composition (persons, race,
    # head-age bin, children, members and workers per age bin), not on its seed_id,
    # so a household that no longer matches its seed (e.g. a gap-fill clone) still
    # swaps to a seed that shares its attributes. Every target differs by exactly
    # one worker in the band, so each swap moves the count by one.
    bins = age_bin_labels[:-1]
    p_seeds = p_seeds.reset_index()
    worker_adjustment_mode = (orca.get_injectable("worker_adjustment_mode")
                              if orca.is_injectable("worker_adjustment_mode")
                              else "controlled_response")
    if worker_adjustment_mode not in {"legacy_full_profile", "controlled_response"}:
        raise ValueError(
            "worker_adjustment_mode must be 'legacy_full_profile' or "
            f"'controlled_response', not {worker_adjustment_mode!r}"
        )
    n_comp = 4
    seed_keys = _swap_key_arrays(hh_seeds, p_seeds, "seed_id", bins)
    near_seed_keys = _swap_key_arrays(
        hh_seeds, p_seeds, "seed_id", bins, include_member_counts=False,
    )
    seed_inc_qt = hh_seeds.inc_qt.astype(int).to_numpy()
    seed_index = _seed_swap_index(seed_keys, seed_inc_qt, hh_seeds.index.to_numpy())
    seed_scope = (orca.get_injectable("worker_adjustment_seed_scope")
                  if orca.is_injectable("worker_adjustment_seed_scope")
                  else "regional")
    if seed_scope not in {"regional", "large_area"}:
        raise ValueError(
            "worker_adjustment_seed_scope must be 'regional' or 'large_area', "
            f"not {seed_scope!r}"
        )
    if seed_scope == "large_area" or worker_adjustment_mode == "controlled_response":
        seed_la = hh_seeds.large_area_id.to_numpy()
        seed_index_by_la = {
            int(large_area_id): _seed_swap_index(
                seed_keys[seed_la == large_area_id],
                seed_inc_qt[seed_la == large_area_id],
                hh_seeds.index.to_numpy()[seed_la == large_area_id],
            )
            for large_area_id in np.unique(seed_la)
        }
        near_seed_index_by_la = {
            int(large_area_id): _seed_swap_index(
                near_seed_keys[seed_la == large_area_id],
                seed_inc_qt[seed_la == large_area_id],
                hh_seeds.index.to_numpy()[seed_la == large_area_id],
            )
            for large_area_id in np.unique(seed_la)
        }
    p_seeds = p_seeds.set_index("seed_id")

    hh_keys = _swap_key_arrays(hh, p, "household_id", bins)
    near_hh_keys = _swap_key_arrays(
        hh, p, "household_id", bins, include_member_counts=False,
    )
    hh_inc_qt = hh.inc_qt.astype(int).to_numpy(copy=True)
    hh_la = hh.large_area_id.to_numpy()
    swapped = np.zeros(len(hh), dtype=bool)
    rung_counts = {"same_la_exact": 0, "same_la_near": 0, "regional_exact": 0}

    # person rows grouped by household (stable, so each household keeps its member
    # order); household_id never changes in this step, so compute once
    p_order = np.argsort(p.household_id.to_numpy(), kind="stable")
    p_hid_sorted = p.household_id.to_numpy()[p_order]

    hh_cols_to_swap = [col for col in hh.columns if col not in ['blkgrp', 'building_id', 'large_area_id']]
    p_cols_to_swap = [col for col in p.columns if col not in ['person_id', 'household_id', 'large_area_id', 'weight']]

    for large_area_id, row in lpr.iterrows():
        select = (
            (p.large_area_id == large_area_id)
            & (p.age >= row.age_min)
            & (p.age <= row.age_max)
        )
        emp_wokers_rate = row[str(iter_var)]
        lpr_workers = int(select.sum() * emp_wokers_rate)
        num_workers = (select & (p.worker == 1)).sum()

        band = bins.index(row.age_min)
        mem_col, wrk_col = n_comp + band, n_comp + len(bins) + band
        step = 1 if lpr_workers > num_workers else -1
        need = abs(int(lpr_workers - num_workers))
        local_seed_index = seed_index_by_la.get(int(large_area_id), {}) \
            if seed_scope == "large_area" or worker_adjustment_mode == "controlled_response" else None
        local_near_seed_index = near_seed_index_by_la.get(int(large_area_id), {}) \
            if worker_adjustment_mode == "controlled_response" else None
        exact_seed_index = local_seed_index if local_seed_index is not None else seed_index
        rng = utils.step_rng("workers_adjustment_add" if step > 0 else "workers_adjustment_drop",
                             large_area_id, row.age_min)
        while need > 0:
            # employ (step=1) a non-working member, or unemploy (step=-1) a worker
            in_la = hh_la == large_area_id
            has_room = (hh_keys[:, mem_col] > hh_keys[:, wrk_col]) if step > 0 \
                else (hh_keys[:, wrk_col] > 0)
            # walk the eligible households in random order and keep the first `need`
            # that have a target (a uniform sample of the swappable ones); targets are
            # looked up in chunks so a small `need` doesn't scan the whole large area
            order = np.flatnonzero(in_la & has_room)
            order = order[rng.permutation(len(order))]
            got_rows, got_targets, got_rungs, n_got, start = [], [], [], 0, 0
            while n_got < need and start < len(order):
                chunk = order[start:start + max(2 * need, 1000)]
                t = _swap_targets(hh_keys[chunk], hh_inc_qt[chunk], wrk_col, step,
                                  exact_seed_index)
                rung = np.full(len(chunk), -1, dtype=np.int8)
                rung[t >= 0] = 0
                if worker_adjustment_mode == "controlled_response":
                    # Same-LA near match relaxes donor person-age membership
                    # counts; receiving-person records are preserved.
                    missing = t < 0
                    if missing.any():
                        t[missing] = _swap_targets(
                            near_hh_keys[chunk][missing], hh_inc_qt[chunk][missing],
                            n_comp + band, step, local_near_seed_index,
                        )
                        rung[missing & (t >= 0)] = 1
                    # Regional exact match is the last donor rung. It changes
                    # neither household location nor detailed person attributes.
                    missing = t < 0
                    if missing.any():
                        t[missing] = _swap_targets(
                            hh_keys[chunk][missing], hh_inc_qt[chunk][missing],
                            wrk_col, step, seed_index,
                        )
                        rung[missing & (t >= 0)] = 2
                found = t >= 0
                got_rows.append(chunk[found])
                got_targets.append(t[found])
                got_rungs.append(rung[found])
                n_got += int(found.sum())
                start += len(chunk)
            if n_got == 0:
                break
            rows = np.concatenate(got_rows)[:need]
            targets = np.concatenate(got_targets)[:need]
            rungs = np.concatenate(got_rungs)[:need]
            hh_to_swap = hh.iloc[rows]
            target_hh_seed_id = pd.Series(targets, index=hh_to_swap.index)
            target_inc_qt = hh_seeds.loc[target_hh_seed_id, "inc_qt"].to_numpy()
            if worker_adjustment_mode == "legacy_full_profile":
                # Retained only for comparison diagnostics.  It replaces the
                # whole profile, including tenure and detailed person fields.
                hh_src = hh_seeds.loc[target_hh_seed_id].reset_index()[hh_cols_to_swap]
                starts = np.searchsorted(p_hid_sorted, hh_to_swap.index.to_numpy(), "left")
                lens = np.searchsorted(p_hid_sorted, hh_to_swap.index.to_numpy(), "right") - starts
                within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
                p_idx_to_update = p.index[p_order[np.repeat(starts, lens) + within]]
                p_src = p_seeds.loc[target_hh_seed_id].reset_index()[p_cols_to_swap]
                for _col in hh_cols_to_swap:
                    hh.loc[hh_to_swap.index, _col] = hh_src[_col].values.astype(hh[_col].dtype)
                for _col in p_cols_to_swap:
                    p.loc[p_idx_to_update, _col] = p_src[_col].values.astype(p[_col].dtype)
            else:
                # Worker adjustment is a controlled response: only the worker
                # pattern and closely related travel inputs respond.  Keep tenure,
                # household structure, location, and detailed person attributes.
                hh_src = hh_seeds.loc[target_hh_seed_id, ["income", "cars"]]
                for _col in ["income", "cars"]:
                    hh.loc[hh_to_swap.index, _col] = hh_src[_col].values.astype(hh[_col].dtype)
                starts = np.searchsorted(p_hid_sorted, hh_to_swap.index.to_numpy(), "left")
                lens = np.searchsorted(p_hid_sorted, hh_to_swap.index.to_numpy(), "right") - starts
                within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
                p_idx_to_update = p.index[p_order[np.repeat(starts, lens) + within]]
                # Change one eligible *receiving* person in the requested age
                # band.  Member IDs do not identify comparable people across
                # households, so donor worker flags must not be copied by row or
                # member ID when detailed recipient ages are preserved.
                band_people = p.loc[p_idx_to_update]
                band_people = band_people[
                    (band_people.age >= row.age_min)
                    & (band_people.age <= row.age_max)
                    & ((band_people.worker == 0) if step > 0 else (band_people.worker == 1))
                ]
                chosen_people = band_people.groupby("household_id", sort=False).head(1).index
                p.loc[chosen_people, "worker"] = 1 if step > 0 else 0
                hh.loc[hh_to_swap.index, "workers"] += step
                for rung_id, rung_name in enumerate(rung_counts):
                    rung_counts[rung_name] += int((rungs == rung_id).sum())
            # Every donor differs by exactly one worker in this age band. Keep
            # the receiving household's own detailed membership counts in state.
            hh_keys[rows, wrk_col] += step
            near_hh_keys[rows, n_comp + band] += step
            hh_inc_qt[rows] = target_inc_qt
            swapped[rows] = True
            need -= len(rows)

        achieved = int((
            (p.large_area_id == large_area_id)
            & (p.age >= row.age_min)
            & (p.age <= row.age_max)
            & (p.worker == True)
        ).sum())
        print(f"[workers_adjustment] LA {large_area_id} age {row.age_min}-{row.age_max}: "
              f"workers {num_workers} -> {achieved} (target {lpr_workers})")
        # swap pool can exhaust before the target is met — surface the shortfall
        # rather than letting it pass silently
        if abs(achieved - lpr_workers) > max(1, int(0.01 * lpr_workers)):
            print(f"WARNING [workers_adjustment] LA {large_area_id} age "
                  f"{row.age_min}-{row.age_max}: employment target not met "
                  f"(achieved {achieved}, target {lpr_workers}, "
                  f"shortfall {lpr_workers - achieved}) — swap pool likely exhausted")

    hh.workers = p.groupby("household_id").worker.sum()
    hh.workers = hh.workers.fillna(0)
    print(f"[workers_adjustment] swapped {int(swapped.sum())} of {len(hh)} households")
    if worker_adjustment_mode == "controlled_response":
        print(f"[workers_adjustment] donor rungs {rung_counts}")

    orca.add_table("households", hh[households.local_columns])
    orca.add_table("persons", p[persons.local_columns])


@orca.step()
def jobs_transition(jobs, annual_employment_control_totals, iter_var):
    ct_emp = annual_employment_control_totals.to_frame()
    ct_emp = ct_emp.reset_index().set_index("year")
    tran = transition.TabularTotalsTransition(ct_emp, "total_number_of_jobs")
    model = transition.TransitionModel(tran)
    j = jobs.to_frame(jobs.local_columns + ["large_area_id"])
    new, added_jobs_idx, _ = model.transition(j, iter_var)
    orca.add_injectable(
        "jobs_large_area_lookup", new.large_area_id, autocall=False, cache=True
    )
    new.loc[added_jobs_idx, "building_id"] = -1
    orca.add_table("jobs", new[jobs.local_columns])


@orca.step()
def jobs_scaling_model(jobs):
    wrap_jobs = jobs
    jobs = jobs.to_frame(jobs.local_columns + ["large_area_id"])
    regional_sectors = {1, 7, 12, 13, 15, 18}
    la_sectors = []

    def random_choice(chooser_ids, alternative_ids, probabilities):
        return pd.Series(
            np.random.choice(
                alternative_ids, size=len(chooser_ids), replace=True, p=probabilities
            ),
            index=chooser_ids,
        )

    jobs_to_place = jobs[jobs.building_id.isnull() | (jobs.building_id == -1)]
    selected = jobs_to_place.sector_id.isin(regional_sectors)
    for (sec, la) in la_sectors:
        selected |= (jobs_to_place.sector_id == sec) & (
            jobs_to_place.large_area_id == la
        )
    jobs_to_place = jobs_to_place[selected]

    if len(jobs_to_place) > 0:
        for (large_area_id, sector), segment in jobs_to_place.groupby(
            ["large_area_id", "sector_id"]
        ):
            counts_by_bid = (
                jobs[
                    (jobs.sector_id == sector)
                    & (jobs.large_area_id == large_area_id)
                    & (jobs.building_id != -1)
                ]
                .groupby(["building_id"])
                .size()
            )
            # !! filter out -1 from the building pool
            counts_by_bid = counts_by_bid[counts_by_bid.index != -1]
            prop_by_bid = counts_by_bid / counts_by_bid.sum()
            choices = random_choice(
                segment.index.values, prop_by_bid.index.values, prop_by_bid.values
            )
            wrap_jobs.update_col_from_series("building_id", choices, cast=True)
    j_after_run = wrap_jobs.to_frame(wrap_jobs.local_columns)
    print(
        "done running job_scaling, remaining jobs in sectors",
        regional_sectors,
        "with -1 building_id: ",
        (
            (j_after_run.building_id == -1)
            & (j_after_run.sector_id.isin(regional_sectors))
        ).sum(),
    )


# Share of capacity a new GQ building is filled to, by type. From base-year GQ
# facility data (licensed_beds vs residents, ~2,250 facilities): dorms/college
# housing run ~95% full, other GQ ~80%. Tunable; set both equal for a flat rate.
_GQ_SEED_OCCUPANCY = {"dorm": 0.95, "other": 0.80}


@orca.step()
def seed_new_gq_buildings(group_quarters, buildings, events_addition, year):
    """
    Populate new GROUP-QUARTERS buildings, immediately BEFORE gq_pop_scaling_model
    (the two steps must stay adjacent and in this order).

    A GQ building added by scheduled_development_events starts empty, and
    gq_pop_scaling_model only clones population among buildings that already hold
    GQ -- so a new dorm/care facility would stay empty. This step fills each
    confirmed new GQ building to a realistic occupancy of its capacity (see
    `_GQ_SEED_OCCUPANCY`); the following scaling step then reconciles each city's
    total to the control (removing the offsetting population from elsewhere).

    A building counts as GQ ONLY if it has `events_addition.gqcap > 0` -- never by
    building type (the developer builds type-52/53 speculatively with no GQ intent;
    dorms/type-93 come only from events). Self-contained w.r.t. external files:
    reads only tables already in the simulation store and derives the gq_code
    demographics from the live group_quarters population.
    """
    # --- confirmed GQ buildings + capacity, from events (the only real source) ---
    # Scheduled-event buildings receive new runtime building IDs. event_id is
    # the stable link from the event input to the appended building.
    ea = events_addition.to_frame(["event_id", "gqcap", "year_built"])
    cap = ea[(ea.gqcap > 0) & (ea.year_built <= year)].groupby("event_id")["gqcap"].sum()
    if len(cap) == 0:
        print("seed_new_gq_buildings %s: no GQ-capacity events; nothing to seed" % year)
        return

    b = buildings.to_frame(["building_type_id", "event_id"])
    gqb = b.loc[b.event_id.isin(cap.index)].copy()       # GQ buildings that exist now
    gqb["gqcap"] = gqb.event_id.map(cap)

    gq = group_quarters.to_frame(group_quarters.local_columns)
    gq["btype"] = gq["building_id"].map(b["building_type_id"])

    # --- demographics profile: P(gq_code | building_type) from live GQ ---
    prof = (gq.dropna(subset=["btype"]).astype({"btype": int})
              .groupby("btype")["gq_code"].value_counts(normalize=True))
    occ = gq["building_id"].value_counts()               # current occupancy per building

    additions = []
    next_id = int(gq.index.max()) + 1
    for bid, brow in gqb.iterrows():
        bt   = int(brow["building_type_id"])
        rate = _GQ_SEED_OCCUPANCY["dorm"] if bt == 93 else _GQ_SEED_OCCUPANCY["other"]
        target = int(round(rate * brow["gqcap"]))
        need = target - int(occ.get(bid, 0))             # top up toward the occupancy target
        if need <= 0:
            continue
        dist = prof[bt] if bt in prof.index.get_level_values(0) \
               else gq["gq_code"].value_counts(normalize=True)
        rng = utils.get_rng("seed_new_gq_buildings", year, bid)
        codes = rng.choice(dist.index.values, size=need, p=dist.values)
        for code, k in pd.Series(codes).value_counts().items():
            picks = (gq[gq["gq_code"] == code]
                     .sample(int(k), replace=True, random_state=rng)
                     [group_quarters.local_columns].copy())
            picks["building_id"] = bid
            picks["gq_code"]     = code
            additions.append(picks)

    if not additions:
        print("seed_new_gq_buildings %s: new GQ buildings already at target occupancy" % year)
        return
    add = pd.concat(additions, ignore_index=True)
    add.index = pd.Index(next_id + np.arange(len(add)), name=gq.index.name)
    n_bldgs = add["building_id"].nunique()
    orca.add_table("group_quarters", pd.concat([gq[group_quarters.local_columns], add]))
    print("seed_new_gq_buildings %s: seeded %d residents into %d GQ buildings"
          % (year, len(add), n_bldgs))


@orca.step()
def gq_pop_scaling_model(group_quarters, group_quarters_control_totals, parcels, year):
    def filter_local_gq(local_gqpop):
        protected = (
            ((local_gqpop.gq_code > 100) & (local_gqpop.gq_code < 200))
            | ((local_gqpop.gq_code > 500) & (local_gqpop.gq_code < 600))
            | (local_gqpop.gq_code == 701)
        )
        return local_gqpop[~protected]

    parcels = parcels.to_frame(parcels.local_columns)
    city_large_area = (
        parcels[["city_id", "large_area_id"]].drop_duplicates().set_index("city_id")
    )

    gqpop = group_quarters.to_frame(
        group_quarters.local_columns + ["city_id", "large_area_id"]
    )

    print("%s gqpop before scaling" % gqpop.shape[0])

    # Defensive: a GQ resident whose building_id no longer resolves to a city
    # (city_id is derived via building_id -> building -> parcel, so a demolished
    # building yields NaN) would be silently skipped by the city loop below and
    # linger as an orphan row pointing at a nonexistent building. Drop them.
    invalid_city = gqpop["city_id"].isna()
    n_invalid = int(invalid_city.sum())
    if n_invalid:
        print(
            "gq_pop_scaling_model: dropping %d GQ residents with unresolved city_id "
            "(building_id missing from buildings, e.g. demolished)" % n_invalid
        )
        gqpop = gqpop[~invalid_city]

    # gqhh = group_quarters_households.to_frame(group_quarters_households.local_columns)
    target_gq = group_quarters_control_totals.to_frame()
    target_gq = target_gq[target_gq.year == year]

    # if no control found, skip this year
    if target_gq.shape[0] == 0:
        print("Warning: No gq controls found for year %s, skipping..." % year)
        return

    # add gq target to city table to iterate (NaN where a city has no control row)
    city_large_area["gq_target"] = target_gq["count"]

    # Defensive: any city that currently has GQ pop must have a control row,
    # otherwise the "no control -> skip" filter below leaves it untouched. Warn
    # loudly rather than silently zeroing it (the previous fillna(0) path would
    # have deleted its non-protected GQ pop).
    control_cities = set(target_gq.index)
    gq_cities_missing_control = [
        c for c in gqpop["city_id"].dropna().unique() if c not in control_cities
    ]
    if gq_cities_missing_control:
        print(
            "WARNING gq_pop_scaling_model: %d city(ies) have GQ pop but no %s control "
            "row; leaving them unchanged: %s"
            % (len(gq_cities_missing_control), year, sorted(gq_cities_missing_control))
        )

    # Only scale cities that have a control row; a NaN target means no control,
    # so skip (do not fillna(0) and delete).
    city_large_area = city_large_area[city_large_area["gq_target"].notna()].sort_index()

    for city_id, row in city_large_area.iterrows():
        local_gqpop = gqpop.loc[gqpop.city_id == city_id]
        diff = int(row.gq_target - len(local_gqpop))
        # diff = target_gq.loc[city_id]["count"] - len(local_gqpop)
        # keep certain GQ pop unchanged
        filtered_gqpop = filter_local_gq(local_gqpop)

        if len(local_gqpop) > 0:
            if len(filtered_gqpop) == 0:
                filtered_gqpop = local_gqpop

            # deterministic per-city stream: reproducible across runs and local
            # (a change in one city does not perturb another's draws)
            rng = utils.get_rng("gq_pop_scaling_model", year, city_id)

            if diff > 0:
                # diff = int(min(len(filtered_gqpop), abs(diff)))
                # if no existing GQ except protected, use large area sample

                # local_gqpop = gqpop.loc[gqpop.large_area_id == row.large_area_id]
                # filtered_gqpop = filter_local_gq(local_gqpop)

                newgq = filtered_gqpop.sample(diff, replace=True, random_state=rng)
                newgq.index = gqpop.index.values.max() + 1 + np.arange(len(newgq))
                newgq["city_id"] = city_id
                gqpop = pd.concat((gqpop, newgq))

            elif diff < 0:
                diff = min(len(filtered_gqpop), abs(diff))
                removegq = filtered_gqpop.sample(diff, replace=False, random_state=rng)
                gqpop.drop(removegq.index, inplace=True)

    print("%s gqpop after scaling" % gqpop.shape[0])
    print(
        "\tgq result - target",
        (gqpop.groupby("city_id").size().fillna(0) - city_large_area.gq_target).sum(),
    )

    orca.add_table("group_quarters", gqpop[group_quarters.local_columns])


@orca.step()
def refiner(jobs, households, buildings, persons, year, refiner_events, group_quarters):
    # #35
    # location_ids = ["b_zone_id", "zone_id", "b_city_id", "city_id", "large_area_id"] # must include b_zone_id, and b_city for 2045 refinder_event table
    location_ids = ["zone_id", "city_id", "large_area_id"]
    jobs_columns = jobs.local_columns
    jobs = jobs.to_frame(jobs_columns + location_ids)
    group_quarters_columns = group_quarters.local_columns
    group_quarters = group_quarters.to_frame(group_quarters_columns + location_ids)
    households_columns = households.local_columns
    households = households.to_frame(households_columns + location_ids)
    households["household_id_old"] = households.index.values
    buildings_local_columns = buildings.local_columns
    buildings = buildings.to_frame(
        buildings.local_columns + location_ids + ["gq_building"]
    )
    dic_agent = {
        "jobs": jobs,
        "households": households,
        "group_quarters": group_quarters,
    }

    refinements = refiner_events.to_frame()
    refinements = refinements[refinements.year == year]
    # inputs have shipped both "Add" and "add"; actions are matched lower-case below
    refinements["action"] = refinements.action.str.lower()
    assert refinements.action.isin(
        {"clone", "subtract_pop", "subtract", "add_pop", "add", "target_pop", "target"}
    ).all(), "Unknown action"
    assert refinements.agents.isin(
        {"jobs", "households", "group_quarters"}
    ).all(), "Unknown agents"

    def add_agents(
        agents, agents_pool, agent_expression, location_expression, number_of_agents
    ):
        """Move from pool to data"""
        bselect = buildings.query(location_expression)
        if len(bselect) <= 0:
            print("We can't find a building to place these agents")
            return agents, agents_pool
        new_building_ids = bselect.sample(number_of_agents, replace=True).index.values
        # maybe use job reallocation instead of random

        # the pool only holds agents removed by earlier subtract records of the same
        # transaction, so it can be non-empty yet hold none matching this expression
        agents_sub_pool = (
            agents_pool.query(agent_expression) if len(agents_pool) > 0 else agents_pool
        )
        if len(agents_sub_pool) > 0:
            if len(agents_sub_pool) >= number_of_agents:
                agents_sample = agents_sub_pool.sample(number_of_agents, replace=False)
            else:
                agents_sample = agents_sub_pool.sample(number_of_agents, replace=True)
            agents_sample.building_id = new_building_ids
            agents_pool.drop(agents_sample.index, inplace=True)
            agents_sample.index = (
                agents.index.values.max() + 1 + np.arange(len(agents_sample))
            )
        else:
            agents_sample = agents.query(agent_expression)
            if len(agents_sample) > 0:
                agents_sample = agents_sample.sample(number_of_agents, replace=True)
                agents_sample.index = (
                    agents.index.values.max() + 1 + np.arange(len(agents_sample))
                )
                agents_sample.building_id = new_building_ids

        agents = pd.concat([agents, agents_sample])
        return agents, agents_pool

    def add_pop_agents(
        agents, agents_pool, agent_expression, location_expression, number_of_agents
    ):
        """Move from pool to data"""
        bselect = buildings.query(location_expression)
        if len(bselect) <= 0:
            print("We can't fined a building to place these agents")
            return agents, agents_pool

        if len(agents_pool) > 0:
            available_agents = agents_pool.query(agent_expression)
            available_agents = available_agents[
                available_agents.persons <= number_of_agents
            ]
            while len(available_agents) > 0 and number_of_agents > 0:
                available_agents = available_agents[
                    available_agents.persons <= number_of_agents
                ]

                if len(available_agents) >= number_of_agents:
                    agents_sample = available_agents.sample(
                        number_of_agents, replace=False
                    )
                else:
                    agents_sample = available_agents.sample(
                        number_of_agents, replace=True
                    )

                agents_sample = agents_sample[
                    agents_sample.persons.cumsum() <= number_of_agents
                ]
                agents_sample.index = (
                    agents.index.values.max() + 1 + np.arange(len(agents_sample))
                )
                agents_sample.building_id = bselect.sample(
                    len(agents_sample), replace=True
                ).index.values
                agents = pd.concat([agents, agents_sample])
                number_of_agents -= agents_sample.persons.sum()
        else:
            available_agents = agents.query(agent_expression)
            available_agents = available_agents[
                available_agents.persons <= number_of_agents
            ]
            while len(available_agents) > 0 and number_of_agents > 0:
                available_agents = available_agents[
                    available_agents.persons <= number_of_agents
                ]
                agents_sample = available_agents.sample(number_of_agents, replace=True)
                agents_sample = agents_sample[
                    agents_sample.persons.cumsum() <= number_of_agents
                ]
                agents_sample.index = (
                    agents.index.values.max() + 1 + np.arange(len(agents_sample))
                )
                agents_sample.building_id = bselect.sample(
                    len(agents_sample), replace=True
                ).index.values
                agents = pd.concat([agents, agents_sample])
                number_of_agents -= agents_sample.persons.sum()
        return agents, agents_pool

    def subtract_agents(
        agents, agents_pool, agent_expression, location_expression, number_of_agents
    ):
        """Move from data to pool"""
        # TODO: Share code with clone_agents then call drop
        available_agents = agents.query(agent_expression)
        bselect = buildings.query(location_expression)
        local_agents = available_agents.loc[
            available_agents.building_id.isin(bselect.index.values)
        ]
        if len(local_agents) > 0 and number_of_agents > 0:
            selected_agents = local_agents.sample(
                min(len(local_agents), number_of_agents)
            )
            agents_pool = pd.concat([agents_pool, selected_agents], ignore_index=True)
            agents.drop(selected_agents.index, inplace=True)
        return agents, agents_pool

    def subtract_pop_agents(
        agents, agents_pool, agent_expression, location_expression, number_of_agents
    ):
        """Move from data to pool"""
        available_agents = agents.query(agent_expression)
        bselect = buildings.query(location_expression)
        local_agents = available_agents.loc[
            available_agents.building_id.isin(bselect.index.values)
        ]
        local_agents = local_agents[local_agents.persons <= number_of_agents]
        while len(local_agents) > 0 and number_of_agents > 0:
            local_agents = local_agents[local_agents.persons <= number_of_agents]
            selected_agents = local_agents.sample(
                min(len(local_agents), number_of_agents)
            )
            selected_agents = selected_agents[
                selected_agents.persons.cumsum() <= number_of_agents
            ]
            number_of_agents -= selected_agents.persons.sum()
            agents_pool = pd.concat([agents_pool, selected_agents], ignore_index=True)
            local_agents.drop(selected_agents.index, inplace=True)
            agents.drop(selected_agents.index, inplace=True)
        return agents, agents_pool

    def clone_agents(
        agents, agents_pool, agent_expression, location_expression, number_of_agents
    ):
        """Copy from data to pool. Don't remove from data!"""
        available_agents = agents.query(agent_expression)
        bselect = buildings.query(location_expression)
        local_agents = available_agents.loc[
            available_agents.building_id.isin(bselect.index.values)
        ]
        if len(local_agents) > 0:
            selected_agents = local_agents.sample(
                min(len(local_agents), number_of_agents)
            )
            agents_pool = pd.concat([agents_pool, selected_agents], ignore_index=True)
        return agents, agents_pool

    def target_agents(
        agents, agent_expression, location_expression, number_of_agents, by_pop=False
    ):
        """Determine whether to add or subtract based on data"""
        #  use for employment event model
        exist_agents = agents.query(agent_expression)
        bselect = buildings.query(location_expression)
        local_agents = exist_agents.loc[
            exist_agents.building_id.isin(bselect.index.values)
        ]

        if by_pop:
            return local_agents.persons.sum() - number_of_agents
        return len(local_agents) - number_of_agents

    for tid, trecords in refinements.groupby("transaction_id"):
        print("** processing transcaction ", tid)
        agent_types = trecords.agents.drop_duplicates()
        assert len(agent_types) == 1, "different agents in same transaction_id"
        agent_type = agent_types.iloc[0]
        agents = dic_agent[agent_type]
        pool = pd.DataFrame(data=None, columns=agents.columns)

        if agent_type == "jobs":
            for _, record in trecords.iterrows():
                buildings.loc[
                    buildings.query(record.location_expression).index, "sp_filter"
                ] = -1  # all job event building will be filtered from reloc and LCM

        for _, record in trecords[trecords.action == "clone"].iterrows():
            print(record)
            agents, pool = clone_agents(
                agents,
                pool,
                record.agent_expression,
                record.location_expression,
                record.amount,
            )

        for _, record in trecords[trecords.action == "subtract_pop"].iterrows():
            print(record)
            assert agent_type == "households"
            agents, pool = subtract_pop_agents(
                agents,
                pool,
                record.agent_expression,
                record.location_expression,
                record.amount,
            )

        for _, record in trecords[trecords.action == "subtract"].iterrows():
            print(record)
            agents, pool = subtract_agents(
                agents,
                pool,
                record.agent_expression,
                record.location_expression,
                record.amount,
            )

        for _, record in trecords[trecords.action == "add_pop"].iterrows():
            print(record)
            assert agent_type == "households"
            agents, pool = add_pop_agents(
                agents,
                pool,
                record.agent_expression,
                record.location_expression,
                record.amount,
            )

        for _, record in trecords[trecords.action == "add"].iterrows():
            print(record)
            agents, pool = add_agents(
                agents,
                pool,
                record.agent_expression,
                record.location_expression,
                record.amount,
            )

        for _, record in trecords[trecords.action == "target_pop"].iterrows():
            print(record)
            assert agent_type == "households"
            diff = target_agents(
                dic_agent[record.agents],
                record.agent_expression,
                record.location_expression,
                record.amount,
                by_pop=True,
            )
            if diff < 0:
                agents, pool = add_pop_agents(
                    agents,
                    pool,
                    record.agents_expression,
                    record.location_expression,
                    abs(diff),
                )
            elif diff > 0:
                agents, pool = subtract_pop_agents(
                    agents,
                    pool,
                    record.agent_expression,
                    record.location_expression,
                    diff,
                )

        for _, record in trecords[trecords.action == "target"].iterrows():
            print(record)
            diff = target_agents(
                dic_agent[record.agents],
                record.agent_expression,
                record.location_expression,
                record.amount,
            )
            if diff < 0:
                print("add: ", abs(diff))
                agents, pool = add_agents(
                    agents,
                    pool,
                    record.agent_expression,
                    record.location_expression,
                    abs(diff),
                )
            elif diff > 0:
                print("subtract: ", abs(diff))
                agents, pool = subtract_agents(
                    agents,
                    pool,
                    record.agent_expression,
                    record.location_expression,
                    diff,
                )
        dic_agent[agent_type] = agents

    if refinements.agents.isin({"jobs"}).sum() > 0:
        jobs = dic_agent["jobs"]
        assert jobs.index.duplicated().sum() == 0, "duplicated index in jobs"
        jobs["large_area_id"] = misc.reindex(buildings.large_area_id, jobs.building_id)
        orca.add_table("jobs", jobs[jobs_columns])
        orca.add_table(
            "buildings", buildings[buildings_local_columns]
        )  # update buildings

    if refinements.agents.isin({"group_quarters"}).sum() > 0:
        group_quarters = dic_agent["group_quarters"]
        assert (
            group_quarters.index.duplicated().sum() == 0
        ), "duplicated index in group_quarters"
        orca.add_table("group_quarters", group_quarters[group_quarters_columns])

    if refinements.agents.isin({"households"}).sum() > 0:
        households = dic_agent["households"]
        assert (
            households.index.duplicated().sum() == 0
        ), "duplicated index in households"
        households["large_area_id"] = misc.reindex(
            buildings.large_area_id, households.building_id
        )
        orca.add_table("households", households[households_columns])

        persons_columns = persons.local_columns
        persons = persons.to_frame(persons_columns)
        pidmax = persons.index.values.max() + 1

        hh_index_lookup = (
            households[["household_id_old"]].reset_index().set_index("household_id_old")
        )
        hh_index_lookup.columns = ["household_id"]
        p = pd.merge(
            persons.reset_index(),
            hh_index_lookup,
            left_on="household_id",
            right_index=True,
        )
        new_p = (p.household_id_x != p.household_id_y).sum()
        p.loc[p.household_id_x != p.household_id_y, "person_id"] = list(
            range(pidmax, pidmax + new_p)
        )
        p["household_id"] = p["household_id_y"]
        persons = p.set_index("person_id")

        assert persons.household_id.isin(
            households.index
        ).all(), "persons.household_id not in households"
        assert len(persons.groupby("household_id").size()) == len(
            households.persons
        ), "households with no persons"
        assert persons.index.duplicated().sum() == 0, "duplicated index in persons"
        orca.add_table("persons", persons[persons_columns])


@orca.step()
def scheduled_development_events(buildings, iter_var, events_addition, refiner_events):
    """Add this year's events_addition rows as buildings.

    - droped residential/mixed-use CONCEPT development
    """
    sched_dev = events_addition.to_frame()
    sched_dev = sched_dev[sched_dev.year_built == iter_var].reset_index(drop=True)
    if len(sched_dev) > 0:
        if "stories" not in sched_dev.columns:
            sched_dev["stories"] = 0
        sched_dev = sched_dev.rename(
            columns={
                "nonres_sqft": "non_residential_sqft",
                "housing_units": "residential_units",
                "build_type": "building_type_id",
            }
        )
        if "dev_type" in sched_dev.columns:
            drop = (sched_dev.dev_type == "CONCEPT") & (sched_dev.residential_units > 0)
            if drop.any():
                print("  CONCEPT: %d events dropped (%d units, %d non-residential sqft)"
                      % (drop.sum(), sched_dev.residential_units[drop].sum(),
                         sched_dev.non_residential_sqft[drop].sum()))
                sched_dev = sched_dev[~drop].reset_index(drop=True)
        if len(sched_dev) == 0:
            return
        source_event_id = sched_dev.event_id.copy()
        sched_dev = add_extra_columns_res(sched_dev)

        sched_dev["hu_filter"] = 0
        sched_dev["sp_filter"] = 0
        sched_dev["event_id"] = source_event_id

        # set sp_filter to -1 to nonres event with refiner events to prevent future reloaction
        refinements = refiner_events.to_frame()
        refinements = refinements[refinements.year >= iter_var]
        for _, record in refinements.iterrows():
            dev_w_ref = sched_dev[sched_dev.non_residential_sqft > 0].query(record.location_expression)
            if len(dev_w_ref) > 0:
                sched_dev.loc[dev_w_ref.index, "sp_filter"] = -1
        b = buildings.to_frame(buildings.local_columns)

        all_buildings = parcel_utils.merge_buildings(b, sched_dev[b.columns], False)
        print(
            "%s of buildings have been added in scheduled development events"
            % (all_buildings.shape[0] - b.shape[0])
        )
        orca.add_table("buildings", all_buildings)
        sync_parcel_improvement_values()

        # Todo: maybe we need to impute some columns
        # Todo: parcel use need to be updated
        # Todo: record dev_id -> building_id


@orca.step()
def scheduled_demolition_events(
    buildings,
    parcels,
    households,
    jobs,
    iter_var,
    events_deletion,
):
    # record baseline impr value
    sync_parcel_improvement_values()

    sched_dev = events_deletion.to_frame()
    sched_dev = sched_dev[sched_dev.year_demo == iter_var].reset_index(drop=True)
    buildings_columns = buildings.local_columns
    if len(sched_dev) > 0:
        buildings = buildings.to_frame(
            buildings_columns + ["city_id"] + ["b_total_jobs", "b_total_households"]
        )
        drop_buildings = buildings[buildings.index.isin(sched_dev.building_id)].copy()
        buildings_idx = drop_buildings.index
        drop_buildings["year_demo"] = iter_var
        drop_buildings["step"] = "scheduled_demolition_events"

        if orca.is_table("dropped_buildings"):
            prev_drops = orca.get_table("dropped_buildings").to_frame()
            orca.add_table("dropped_buildings", pd.concat([drop_buildings, prev_drops]))
        else:
            orca.add_table("dropped_buildings", drop_buildings)

        new_buildings_table = buildings.drop(buildings_idx)[buildings_columns]
        orca.add_table("buildings", new_buildings_table)

        # unplace HH
        # todo: use orca.update_col_from_series
        households = households.to_frame(households.local_columns)
        households.loc[
            households.building_id.isin(sched_dev.building_id), "building_id"
        ] = -1
        orca.add_table("households", households)

        # unplace jobs
        # todo: use orca.update_col_from_series
        jobs = jobs.to_frame(jobs.local_columns)
        jobs.loc[jobs.building_id.isin(sched_dev.building_id), "building_id"] = -1
        orca.add_table("jobs", jobs)
        # reset pct_undev to 0 for parcels left with no buildings after demolition
        remaining_pids = set(new_buildings_table.parcel_id)
        parcels_idx_to_update = [
            pid
            for pid in set(drop_buildings.parcel_id)
            if pid not in remaining_pids
        ]
        pct_undev_update = pd.Series(0, index=parcels_idx_to_update)
        parcels.update_col_from_series("pct_undev", pct_undev_update, cast=True)
        sync_parcel_improvement_values()


@orca.step()
def random_demolition_events(
    buildings, parcels, households, jobs, year, demolition_rates
):
    demolition_rates = demolition_rates.to_frame()
    base_year = orca.get_injectable("base_year")
    final_year = orca.get_injectable("final_year")
    demolition_rates *= 0.1 + (1.0 - 0.1) * (final_year - year) / (final_year - base_year)
    buildings_columns = buildings.local_columns
    buildings = buildings.to_frame(
        buildings.local_columns + ["city_id"] + ["b_total_jobs", "b_total_households"]
    )

    b = buildings.copy()
    allowed = variables.parcel_is_allowed_2055(purpose="demolition")
    allowed_b = b.parcel_id.isin(allowed[allowed].index)
    buildings_idx = []

    def sample(targets, type_b, accounting, weights):
        # #35
        # for b_city_id, target in targets[targets > 0].items():
        #     rel_b = type_b[type_b.b_city_id == b_city_id]
        for city_id, target in targets[targets > 0].items():
            rel_b = type_b[type_b.city_id == city_id]
            rel_b = rel_b[rel_b[accounting] <= target]
            size = min(len(rel_b), int(target))
            if size > 0:
                rel_b = rel_b.sample(size, weights=rel_b[weights],
                                     random_state=utils.step_rng("mcd_hu_sampling_res", city_id))
                rel_b = rel_b[rel_b[accounting].cumsum() <= int(target)]
                buildings_idx.append(rel_b.copy())

    b.loc[allowed_b, "wj"] = 1.0 / (1.0 + np.log1p(b.loc[allowed_b, "b_total_jobs"]))
    nonres_b = b.loc[allowed_b]
    sample(
        demolition_rates.typenonsqft,
        nonres_b[nonres_b.non_residential_sqft > 0],
        "non_residential_sqft",
        "wj",
    )
    nonres_b = b.non_residential_sqft == 0
    b.loc[allowed_b & nonres_b, "wh"] = 1.0 / (
        1.0 + np.log1p(b.loc[allowed_b & nonres_b, "b_total_households"])
    )
    filter_b = b.loc[allowed_b & nonres_b]
    sample(
        demolition_rates.type81units,
        filter_b[filter_b.building_type_id == 81],
        "residential_units",
        "wh",
    )
    sample(
        demolition_rates.type82units,
        filter_b[filter_b.building_type_id == 82],
        "residential_units",
        "wh",
    )
    sample(
        demolition_rates.type83units,
        filter_b[filter_b.building_type_id == 83],
        "residential_units",
        "wh",
    )
    # sample(demolition_rates.type84units, b[b.building_type_id == 84], 'residential_units', 'wh')

    # github issue #30
    if not buildings_idx:
        return

    drop_buildings = pd.concat(buildings_idx).copy()
    drop_buildings = drop_buildings[~drop_buildings.index.duplicated(keep="first")]
    buildings_idx = drop_buildings.index
    drop_buildings["year_demo"] = year
    drop_buildings["step"] = "random_demolition_events"

    if orca.is_table("dropped_buildings"):
        prev_drops = orca.get_table("dropped_buildings").to_frame()
        orca.add_table("dropped_buildings", pd.concat([drop_buildings, prev_drops]))
    else:
        orca.add_table("dropped_buildings", drop_buildings)

    new_buildings_table = buildings[buildings_columns].drop(buildings_idx)

    orca.add_table("buildings", new_buildings_table)

    # unplace HH
    # todo: use orca.update_col_from_series
    households = households.to_frame(households.local_columns)
    households.loc[households.building_id.isin(buildings_idx), "building_id"] = -1
    orca.add_table("households", households)

    # unplace jobs
    # todo: use orca.update_col_from_series
    jobs = jobs.to_frame(jobs.local_columns)
    jobs.loc[jobs.building_id.isin(buildings_idx), "building_id"] = -1
    orca.add_table("jobs", jobs)
    # reset pct_undev to 0 for parcels left with no buildings after demolition
    remaining_pids = set(new_buildings_table.parcel_id)
    parcels_idx_to_update = [
        pid
        for pid in set(drop_buildings.parcel_id)
        if pid not in remaining_pids
    ]
    pct_undev_update = pd.Series(0, index=parcels_idx_to_update)
    parcels.update_col_from_series("pct_undev", pct_undev_update, cast=True)
    sync_parcel_improvement_values()


# ── Demolition scoring helpers ────────────────────────────────────────────────

_DEMO_CFG_CACHE = {}   # avoids re-reading YAML every simulation year

def _load_demolition_cfg():
    path = os.path.join(misc.configs_dir(), "demolition_model.yaml")
    mtime = os.path.getmtime(path)
    if _DEMO_CFG_CACHE.get("mtime") != mtime:
        with open(path) as f:
            _DEMO_CFG_CACHE["cfg"]   = yaml.load(f, Loader=yaml.FullLoader)
            _DEMO_CFG_CACHE["mtime"] = mtime
    return _DEMO_CFG_CACHE["cfg"]


def _odds_score(df, section):
    """Selection weight exp(sum coef * standardized feature) for rows in df.

    The weight is used only to rank buildings inside one sampling stratum, so
    it has no intercept. A feature that the yaml names but df lacks is an error:
    skipping it would silently change the model.
    """
    missing = [f for f in section["coef"] if f not in df.columns]
    if missing:
        raise KeyError(f"demolition model features missing from buildings: {missing}")
    z = sum(
        section["coef"][f] * (df[f].fillna(section["feature_mean"][f]) - section["feature_mean"][f])
        / section["feature_std"][f]
        for f in section["coef"]
    )
    return pd.Series(np.exp(np.clip(z, -50.0, 50.0)), index=df.index)


_DEMO_PRESSURE_CACHE = {}   # per-city baseline + rolling history for the dynamic pressure index


def _city_pressure_signals(b_eligible):
    """Per-city means of three endogenous 'teardown pressure' proxies.

    Older average age, higher vacancy, and a higher land-vs-improvement
    value ratio all correlate with elevated demolition risk in the
    calibration data -- aggregating them to city level gives a proxy for
    how a city's redevelopment pressure is shifting, built entirely from
    data the simulation already maintains and updates every year.
    """
    g = b_eligible.groupby("city_id")
    return pd.DataFrame({
        "age":  g["building_age"].mean(),
        "vac":  g["res_vacancy_rate"].mean(),
        "ltir": g["land_to_impr_ratio"].mean(),
    })


def _demolition_pressure_ratio(b_eligible, year, base_year, window=5):
    """City-level multiplier reflecting how 'teardown pressure' has moved
    relative to the base year, smoothed to damp feedback-loop oscillation.

    demolition_rates is a STATIC snapshot (one row per city_id, no year
    dimension): left alone it reproduces the same relative geography for
    every simulated year. This ratio lets RELATIVE emphasis across cities
    drift with conditions the simulation already tracks (aging stock,
    vacancy, land-to-improvement value) while the calibrated baseline still
    anchors the overall pattern (ratio == 1.0 in the base year). See
    "Dynamic Pressure Index" in docs/models/demolition.md for the rationale,
    the damping design, and known limitations of this proxy.
    """
    signals = _city_pressure_signals(b_eligible)

    if "baseline" not in _DEMO_PRESSURE_CACHE:
        _DEMO_PRESSURE_CACHE["baseline"] = signals
        _DEMO_PRESSURE_CACHE["history"]  = {}

    base = _DEMO_PRESSURE_CACHE["baseline"]
    ratios = pd.DataFrame({
        col: signals[col] / base[col].clip(lower=1e-6)
        for col in signals.columns
    }).reindex(base.index)
    composite = ratios.mean(axis=1).fillna(1.0)

    # Rolling average over `window` years damps year-to-year sampling noise
    # and the demolition -> vacancy -> demolition feedback loop; the clip
    # keeps a single anomalous year from whipsawing the control totals.
    hist = _DEMO_PRESSURE_CACHE["history"]
    hist[year] = composite
    recent = [hist[y] for y in sorted(hist) if y > year - window]
    smoothed = pd.concat(recent, axis=1).mean(axis=1)
    return smoothed.clip(lower=0.5, upper=2.0)


@orca.step()
def scored_demolition_events(buildings, parcels, households, jobs, year, demolition_rates, base_year,
                             demolition_stock_rates, target_res_vacancies_mcd):
    """
    Scored replacement for random_demolition_events.

    Buildings are weighted by exp(coef . standardized features) from a logit
    with stratum fixed effects (scripts/estimation/demolition_calibration.py): residential uses
    age, improvement value per sqft and land-to-improvement ratio, with one
    model for Detroit and one for the other areas; non-residential uses age.
    They are sampled to hit city-level control totals: with volume_method
    fixed_volume, the 2021-2024 volumes in demolition_rates; with stock_rate,
    rate x current stock from demolition_stock_rates (demolition_stock.py), plus
    the Detroit vacant-house exemption and vacancy floor; fractional targets are
    rounded with a seeded draw.

    When configs/demolition_model.yaml has is_calibrated=false the function
    falls back to the original inverse-log-occupancy weights so the simulation
    runs unchanged until calibration_demolition.py has been executed.
    """
    cfg              = _load_demolition_cfg()
    res_calibrated    = cfg.get("residential", {}).get("is_calibrated", False)
    nonres_calibrated = cfg.get("nonresidential", {}).get("is_calibrated", False)
    rate_mult         = cfg.get("scenario_rate_multiplier", 1.0)
    min_age           = cfg.get("min_age_eligible", 10)
    impr_to_land      = cfg.get("max_impr_to_land_ratio", 1)
    max_res_occ       = cfg.get("max_res_occupancy_eligible")
    max_nonres_occ    = cfg.get("max_nonres_occupancy_eligible")
    any_calibrated    = res_calibrated or nonres_calibrated
    method            = cfg.get("volume_method", "fixed_volume")
    stock_mode        = method == "stock_rate"

    buildings_columns = buildings.local_columns
    b = buildings.to_frame(
        buildings_columns + [
            "city_id", "b_total_jobs", "b_total_households", "job_spaces",
            "building_age", "vacant_residential_units", "res_vacancy_rate",
            "impr_value_per_sqft", "land_to_impr_ratio",
        ]
    )

    # Detroit (large_area_id 5) has its own residential model (large_area_id is on
    # parcels). parcel_sqft is for the storefront rule below.
    pcl = parcels.to_frame(["large_area_id", "parcel_sqft"])
    la_b = b.parcel_id.map(pcl.large_area_id)
    is_detroit = la_b.eq(5)

    # ── Eligibility ──────────────────────────────────────────────────────────
    not_eligible = pd.Series(False, index=b.index)
    if any_calibrated:
        # -1 is protected, not any negative: -2 marks an abandoned building, which
        # is excluded from the LCMs but is still a demolition candidate
        not_eligible |= (b.building_age < min_age) | (b.sp_filter == -1) | (b.event_id > 0)
        if max_res_occ is not None:
            res_occ = 1.0 - b["res_vacancy_rate"]
            not_eligible |= (b.residential_units > 0) & (res_occ > max_res_occ)
        if max_nonres_occ is not None:
            nonres_occ = b["b_total_jobs"] / b["job_spaces"].clip(lower=1)
            not_eligible |= (b.non_residential_sqft > 0) & (nonres_occ > max_nonres_occ)

    # Main-street storefronts. Shops, restaurants, leisure and small offices on a
    # small commercially zoned lot are the walkable downtown pattern
    storefront = (
        b.building_type_id.isin([21, 23, 61, 65]) # retail, office, leisure, restaurant
        & b.parcel_id.map(orca.get_table("zoning").future_use).isin(
            ["MIXED USE", "COMMERCIAL"])
        & (b.parcel_id.map(pcl.parcel_sqft) <= 15000) # small parcel gate
    )
    not_eligible |= storefront
    eligible = ~not_eligible
    print("  [demolition] %d main-street storefronts protected" % storefront.sum())

    # ── Control totals: scenario multiplier × dynamic pressure ──────────────
    # demolition_rates is the average annual volume of 2021-2024 (from
    # scripts/estimation/demolition_calibration.py), held constant over the forecast.

    # demolition_rates is a STATIC city-level snapshot with no year dimension --
    # on its own it reproduces the SAME relative geography for every simulated
    # year. _demolition_pressure_ratio lets that geography drift with
    # conditions the simulation already tracks each year (aging stock,
    # vacancy, land-to-improvement value), anchored to the calibrated
    # baseline so it only shifts RELATIVE emphasis across cities, not the
    # overall volume. See "Dynamic Pressure
    # Index" in docs/models/demolition.md for the full rationale.
    if stock_mode:
        # Stock measured here, after scheduled demolition. The stock changes every
        # year, so the pressure ratio is not used (it moved < 2% of the volume).
        sp = demolition_stock.stock_rate_cfg(cfg)
        b_stock = b.assign(households=b["b_total_households"])
        # protected storefronts are not in the non-res stock
        stock = demolition_stock.stock_by_city(b_stock, la_b, sp, exclude=storefront)
        if len(demolition_stock_rates) == 0:
            raise FileNotFoundError(
                "volume_method stock_rate needs configs/demolition_stock_rates.csv "
                "(PYTHONPATH=. python scripts/estimation/demolition_calibration.py --stock-rates-only)")
        rates, city_la, city_floor = demolition_stock.rates_by_city(demolition_stock_rates.to_frame())
        demolition_rates = demolition_stock.stock_targets(stock, rates, rate_mult)
        # non-res target capped by the city's 2021-2024 volume
        _nr = demolition_stock.NONRES_CATEGORY
        _before = demolition_rates[_nr].sum()
        demolition_rates[_nr] = demolition_stock.nonres_history_cap(
            demolition_rates[_nr], demolition_stock_rates.to_frame(), stock[_nr],
            sp["nonres_cap_mult"], sp["nonres_cap_floor"])
        print("  [demolition] non-res history cap: target %.0f -> %.0f sqft" % (
            _before, demolition_rates[_nr].sum()))
        # vacancy response (default off): outside Detroit, the residential target is at
        # least rate x vacant units of the type (2021-2024: about 1.1% of the vacant units
        # a year, ACS; reviews/demolition_response). The vacancy floor below still applies.
        _vr = cfg.get("vacancy_response", {}) or {}
        if _vr.get("enabled", False):
            _res_cats = list(demolition_stock.RES_CATEGORIES)
            _vt = demolition_stock.vacancy_targets(b_stock, la_b, sp, float(_vr["rate"]) * rate_mult)
            _vt = _vt.reindex(index=demolition_rates.index, fill_value=0.0)
            _before = demolition_rates[_res_cats].sum().sum()
            demolition_rates[_res_cats] = np.maximum(demolition_rates[_res_cats], _vt[_res_cats])
            if float(_vr.get("excess_share", 0) or 0) > 0:
                # remove a share of the vacant units above the city's target vacancy each
                # year (Detroit 2010-2019: ~8% of its excess vacant units a year)
                _res_b = b_stock[(b_stock.residential_units > 0) & ~la_b.isin(sp["detroit_la_ids"])]
                _units = _res_b.groupby("city_id")["residential_units"].sum()
                _hh = _res_b.groupby("city_id")["households"].sum()
                # band: the excess is counted above target + excess_margin (default 0)
                _margin = float(_vr.get("excess_margin", 0) or 0)
                _tv = target_res_vacancies_mcd.to_frame()[str(year)] + _margin
                _et = demolition_stock.excess_vacancy_targets(
                    demolition_stock.vacancy_targets(b_stock, la_b, sp, 1.0), _units, _hh, _tv,
                    float(_vr["excess_share"]) * rate_mult)
                _et = _et.reindex(index=demolition_rates.index, columns=_res_cats, fill_value=0.0)
                _raw = _et.sum(axis=1)
                _normal = demolition_rates[_res_cats].sum(axis=1)
                # cap: the excess part of a city at most multiple x max(2021-2024 units a year,
                # min_units) (default off); the normal targets are not capped
                _cap_cfg = _vr.get("excess_cap", {}) or {}
                _cap = _missing = pd.Series(np.nan, index=_et.index)
                if _cap_cfg.get("enabled", False):
                    _et, _cap, _missing = demolition_stock.cap_excess(
                        _et, demolition_stock.residential_history(demolition_stock_rates.to_frame()),
                        float(_cap_cfg["multiple"]), float(_cap_cfg["min_units"]))
                print("  [demolition] excess-vacancy target %.0f units (share %.2f, margin %.3f), "
                      "after cap %.0f" % (_raw.sum(), float(_vr["excess_share"]), _margin, _et.sum().sum()))
                demolition_rates[_res_cats] = np.maximum(demolition_rates[_res_cats], _et)
                # per-city parts, before the vacancy floor (actual removals: volume log)
                _xl = pd.DataFrame({"year": year, "normal_target": _normal, "excess_raw": _raw,
                                    "cap": _cap, "history_missing": _missing,
                                    "excess_capped": _et.sum(axis=1),
                                    "final_target": demolition_rates[_res_cats].sum(axis=1)})
                _xl = _xl[(_xl.excess_raw > 0) | (_xl.normal_target > 0)]
                _run = (os.path.basename(orca.get_injectable("data_out_dir"))
                        if orca.is_injectable("data_out_dir") else "test")
                _xp = os.path.join("runs", "simulate_logs", f"demolition_excess_{_run}.csv")
                os.makedirs(os.path.dirname(_xp), exist_ok=True)
                _xl.rename_axis("city_id").to_csv(_xp, mode="a", header=not os.path.exists(_xp))
            print("  [demolition] vacancy response: residential target %.0f -> %.0f units" % (
                _before, demolition_rates[_res_cats].sum().sum()))
    else:
        demolition_rates = demolition_rates.to_frame()
        if any_calibrated:
            pressure = _demolition_pressure_ratio(b[eligible], year, base_year)
            adjusted_rates = demolition_rates.mul(pressure, axis=0).fillna(demolition_rates)
            base_totals = demolition_rates.sum(axis=0)
            adjusted_totals = adjusted_rates.sum(axis=0).replace(0, np.nan)
            demolition_rates = adjusted_rates.mul(base_totals / adjusted_totals, axis=1).fillna(0)
        demolition_rates = demolition_rates * rate_mult
    pre_floor_targets = demolition_rates.copy()

    # ── Demolition scores ────────────────────────────────────────────────────
    if res_calibrated:
        res_score    = _odds_score(b, cfg["residential"]).where(
            ~is_detroit, _odds_score(b, cfg["residential_detroit"]))
    else:
        # Fallback: inverse-log-occupancy (identical to old random_demolition_events)
        res_score    = 1.0 / (1.0 + np.log1p(b["b_total_households"]))

    if nonres_calibrated:
        nonres_score = _odds_score(b, cfg["nonresidential"])
    else:
        # Fallback: inverse-log-occupancy (identical to old random_demolition_events)
        nonres_score = 1.0 / (1.0 + np.log1p(b["b_total_jobs"]))

    b["res_score"]    = res_score.where(eligible, 0.0)
    b["nonres_score"] = nonres_score.where(eligible, 0.0)

    # ── Sampling ─────────────────────────────────────────────────────────────
    allowed   = variables.parcel_is_allowed_2055(
        impr_to_land_ratio=impr_to_land, purpose="demolition")
    allowed_b = b.parcel_id.isin(allowed[allowed].index)

    # Detroit vacant houses skip the value rule (improvement > ratio x land):
    # Detroit land values are near zero, so the rule blocks almost every house.
    exempt = pd.Series(False, index=b.index)
    if stock_mode:
        exempt = demolition_stock.vacant_pool_mask(b_stock, la_b, sp)
        allowed_nv = variables.parcel_is_allowed_2055(
            impr_to_land_ratio=np.inf, purpose="demolition")
        allowed_b = allowed_b | (exempt & b.parcel_id.isin(allowed_nv[allowed_nv].index))

    buildings_idx = []

    # Step-by-step volume per stratum, to find which rule limits demolition
    volume_log = []
    space_trimmed = []  # buildings per city taken out of the selection by the job-space budget

    def sample(targets, type_b, accounting, score_col, category, space_cap=None, space_btypes=()):
        # space_cap: job spaces per city the selection may remove (business target floor)
        for city_id, target in targets[targets > 0].items():
            rel_b = type_b[type_b.city_id == city_id]
            if stock_mode:
                u = utils.step_rng("demolition_rounding", city_id, category).random()
                limit = demolition_stock.round_target(target, u)
            else:
                limit = target  # unchanged fixed-volume rule
            row = {"year": year, "method": method, "category": category, "city_id": city_id,
                   "stock": stock.at[city_id, category] if stock_mode and city_id in stock.index else np.nan,
                   "rate": rates.at[city_id, category] if stock_mode and city_id in rates.index else np.nan,
                   "target": pre_floor_targets.at[city_id, category], "post_floor_target": target,
                   "rounded": limit if stock_mode else np.nan,
                   "eligible": rel_b[accounting].sum(),
                   "exempt_eligible": rel_b.loc[exempt.reindex(rel_b.index, fill_value=False), accounting].sum()}
            rel_b = rel_b[rel_b[accounting] <= limit]
            row.update(after_size_filter=rel_b[accounting].sum(), demolished=0)
            volume_log.append(row)
            size = min(len(rel_b), int(limit))
            if size > 0:
                # Use numpy Generator.choice for weighted sampling without
                # replacement; pandas 3 imposes size*max_weight<=1 which
                # fails when one building has a dominant score.
                w    = rel_b[score_col].fillna(1e-6).clip(lower=1e-6)
                rng = utils.step_rng("mcd_hu_sampling_nonres", city_id)
                w_arr = w.to_numpy(dtype=float, copy=True)
                w_arr /= w_arr.sum()
                chosen = rng.choice(len(rel_b), size=size, replace=False, p=w_arr)
                sampled = rel_b.iloc[chosen]
                sampled = sampled[sampled[accounting].cumsum() <= int(limit)]
                if space_cap is not None and city_id in space_cap.index:
                    n = len(sampled)
                    sampled = vacancy_floor.trim_to_space_cap(sampled, space_cap[city_id], space_btypes)
                    space_trimmed.append(n - len(sampled))
                row["demolished"] = sampled[accounting].sum()
                buildings_idx.append(sampled)

    nonres_ok = allowed_b & eligible
    _space_cap, _btype_group = None, {}
    if stock_mode:
        # Detroit mixed-use buildings with households are not demolished either
        nonres_ok &= ~la_b.isin(sp["detroit_la_ids"]) | (b["b_total_households"] == 0)
        # Business target floor (default off): scored business demolition stops where the city's
        # job-space vacancy would fall below its target vacancy of the year minus a tolerance
        # (reviews/joint_supply_1201/nonres_floor_screen.py, 2026-12-01).
        _ntf = (cfg.get("vacancy_floor", {}) or {}).get("nonres_target_floor", {}) or {}
        if _ntf.get("enabled", False):
            _groups = {grp: v for grp, v in orca.get_injectable("btype_form_map").items() if grp != "residential"}
            _btype_group = {bt: grp for grp, gdef in _groups.items() for bt in gdef["btypes"]}
            _j = jobs.to_frame(["building_id", "home_based_status"])
            _nonhome = _j[_j.home_based_status == 0].building_id.value_counts()
            _tgt = orca.get_table("target_nonres_vacancies_mcd").to_frame()[str(year)].astype(float)
            _cap = vacancy_floor.nonres_target_floor_cap(
                b, _nonhome, _tgt, _btype_group, float(_ntf.get("tolerance", 0.0)))
            # sqft: approximate volume target; job spaces: exact budget on the selected buildings
            _space_cap = _cap["job_spaces"]
            _before = demolition_rates["typenonsqft"].sum()
            _capped = np.minimum(demolition_rates["typenonsqft"],
                                 _cap["sqft"].reindex(demolition_rates.index).fillna(np.inf))
            demolition_rates["typenonsqft"] = _capped
            print("  [demolition] business target floor (tolerance %.3f): target %.0f -> %.0f sqft"
                  % (float(_ntf.get("tolerance", 0.0)), _before, _capped.sum()))
    nonres_eligible = b.loc[nonres_ok]
    sample(
        demolition_rates.typenonsqft,
        nonres_eligible[nonres_eligible.non_residential_sqft > 0],
        "non_residential_sqft",
        "nonres_score",
        "typenonsqft",
        space_cap=_space_cap,
        space_btypes=list(_btype_group),
    )
    if _space_cap is not None:
        print("  [demolition] business target floor: job-space budget removed %d buildings from the "
              "selection in %d cities" % (sum(space_trimmed), sum(n > 0 for n in space_trimmed)))
    res_ok = allowed_b & eligible & (b.non_residential_sqft == 0)
    if stock_mode:
        # In Detroit only fully vacant pool buildings: demolition moves no households
        res_ok &= ~la_b.isin(sp["detroit_la_ids"]) | exempt
    res_eligible = b.loc[res_ok]
    if stock_mode:
        # Vacancy floor: the residential targets of a city share one cap, so its
        # vacancy does not fall below its floor. Detroit neighborhoods use floor_c;
        # with vacancy_floor enabled, all other cities get max(res_min, share x base).
        floor_cities = city_la[city_la.isin(sp["detroit_la_ids"])].index
        vf = cfg.get("vacancy_floor", {}) or {}
        if vf.get("enabled", False):
            base_vac = target_res_vacancies_mcd.to_frame()[str(base_year)]
            other_floor = pd.Series(vacancy_floor.floor_rate(
                base_vac, vf.get("res_share_of_base", vf["share_of_base"]), vf["res_min"]), index=base_vac.index)
            floor_cities = city_la.index
        # Detroit target floor (default off): a Detroit neighborhood is not demolished below
        # its target vacancy of the year. The city programs that drove the 2014-2025
        # demolitions have ended (reviews/city_factors_1112, 2026-11-13).
        detroit_tv = (target_res_vacancies_mcd.to_frame()[str(year)]
                      if vf.get("detroit_target_floor", False) else None)
        detroit_cap_units = 0.0
        res_cats = list(demolition_stock.RES_CATEGORIES)
        res_b = b[b.residential_units > 0]
        units = res_b.groupby("city_id")["residential_units"].sum()
        vacant = res_b["vacant_residential_units"].clip(lower=0).groupby(res_b["city_id"]).sum()
        avail = (res_eligible.groupby(["city_id", "building_type_id"])["residential_units"].sum()
                 .unstack().rename(columns={v: k for k, v in demolition_stock.RES_CATEGORIES.items()}))
        for city_id in floor_cities.intersection(demolition_rates.index):
            if city_la.get(city_id) in sp["detroit_la_ids"]:
                floor_c = city_floor.get(city_id, sp["floor_min"])
                if detroit_tv is not None:
                    floor_c = max(floor_c, float(detroit_tv.get(city_id, floor_c)))
                    detroit_cap_units += float(np.nan_to_num(demolition_stock.floor_cap(
                        vacant.get(city_id, 0), units.get(city_id, 0), floor_c)))  # 555: no housing, no floor
            else:
                floor_c = other_floor.get(city_id, vf["res_min"])
            cap = float(demolition_stock.floor_cap(vacant.get(city_id, 0), units.get(city_id, 0),
                                                   floor_c))
            have = avail.loc[city_id] if city_id in avail.index else pd.Series(0.0, index=res_cats)
            demolition_rates.loc[city_id, res_cats] = demolition_stock.allocate_cap(
                demolition_rates.loc[city_id, res_cats], cap, have).values
        if detroit_tv is not None:
            print("  [demolition] Detroit target floor: units above the target vacancy %.0f" % detroit_cap_units)
    sample(demolition_rates.type81units, res_eligible[res_eligible.building_type_id == 81], "residential_units", "res_score", "type81units")
    sample(demolition_rates.type82units, res_eligible[res_eligible.building_type_id == 82], "residential_units", "res_score", "type82units")
    sample(demolition_rates.type83units, res_eligible[res_eligible.building_type_id == 83], "residential_units", "res_score", "type83units")

    run_name = os.path.basename(orca.get_injectable("data_out_dir")) if orca.is_injectable("data_out_dir") else "test"
    log_path = os.path.join("runs", "simulate_logs", f"demolition_volume_{run_name}.csv")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    pd.DataFrame(volume_log).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)

    if not buildings_idx:
        return

    drop_buildings = pd.concat(buildings_idx).copy()
    drop_buildings = drop_buildings[~drop_buildings.index.duplicated(keep="first")]
    buildings_idx  = drop_buildings.index
    drop_buildings["year_demo"]           = year
    drop_buildings["demolition_pathway"]  = "scored" if any_calibrated else "legacy"
    drop_buildings["step"]                = "scored_demolition_events"

    if orca.is_table("dropped_buildings"):
        prev_drops = orca.get_table("dropped_buildings").to_frame()
        orca.add_table("dropped_buildings", pd.concat([drop_buildings, prev_drops]))
    else:
        orca.add_table("dropped_buildings", drop_buildings)

    new_buildings_table = b[buildings_columns].drop(buildings_idx)
    orca.add_table("buildings", new_buildings_table)

    households = households.to_frame(households.local_columns)
    households.loc[households.building_id.isin(buildings_idx), "building_id"] = -1
    orca.add_table("households", households)

    jobs = jobs.to_frame(jobs.local_columns)
    jobs.loc[jobs.building_id.isin(buildings_idx), "building_id"] = -1
    orca.add_table("jobs", jobs)

    remaining_pids = set(new_buildings_table.parcel_id)
    parcels_idx_to_update = [
        pid
        for pid in set(drop_buildings.parcel_id)
        if pid not in remaining_pids
    ]
    pct_undev_update = pd.Series(0, index=parcels_idx_to_update)
    parcels.update_col_from_series("pct_undev", pct_undev_update, cast=True)

    sync_parcel_improvement_values()

    print(
        f"scored_demolition_events {year}: dropped {len(buildings_idx):,} buildings "
        f"({'calibrated' if any_calibrated else 'legacy weights'})"
    )


def parcel_average_price(use):
    parcels_wrapper = orca.get_table("parcels")
    if len(orca.get_table("nodes_walk")) == 0:
        return pd.Series(index=parcels_wrapper.index)
    cfg = orca.get_injectable("btype_form_map")
    form_to_col = {f: col for col, v in cfg.items() for f in v["forms"]}
    col = form_to_col.get(use, use)
    return misc.reindex(orca.get_table("nodes_walk")[col], parcels_wrapper.nodeid_walk)


@orca.injectable("cost_shifters")
def shifters():
    with open(os.path.join(misc.configs_dir(), "cost_shifters.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
        return cfg


def cost_shifter_callback(self, form, df, costs):
    yr = orca.get_injectable("year")
    # the proforma costs are in construction_cost_year dollars: inflate from that year to the
    # simulation year (REMI growth on) or to the base year (off: prices stay in base-year dollars)
    pce_ratios = orca.get_injectable("remi_pce_ratios")
    cost_year = orca.get_injectable("construction_cost_year")
    to_year = yr if orca.get_injectable("remi_price_growth") else orca.get_injectable("remi_base_year")
    costs = costs * pce_ratios.get(to_year, 1.0) / pce_ratios[cost_year]
    shifter_cfg = orca.get_injectable("cost_shifters")["calibration"]
    # housing: no shifters (Apr 2026); business: switch, the city shifters date from 2017-2023
    if form in orca.get_injectable("res_forms") or not shifter_cfg.get("apply_non_residential", True):
        return costs
    geography = shifter_cfg["calibration_geography_id"]
    shifters = shifter_cfg["proforma_cost_shifters"]["non_residential"]
    for geo, geo_df in df.reset_index().groupby(geography):
        shifter = shifters.get(geo, 1.0)
        costs[:, geo_df.index] *= shifter
    return costs


@orca.step("feasibility")
def feasibility(parcels, buildings, btype_form_map):
    bldgs = buildings.to_frame(
        ["large_area_id", "sqft_price_res", "sqft_price_nonres", "building_type_id",
         "parcel_id", "residential_units"]
    )
    pcl_la_s = parcels.to_frame(["large_area_id"])["large_area_id"]

    # Enforce single-building constraint for SF parcels (land_use_type_id=11).
    # (phased parcels keep their remaining land for the next phase)
    sf_parcel_ids = set(
        parcels.to_frame(["land_use_type_id", "land_phased"])
        .query("land_use_type_id == 11 and not land_phased").index
    )
    occupied_sf = (
        bldgs[(bldgs["parcel_id"].isin(sf_parcel_ids)) & (bldgs["residential_units"] > 0)]
        ["parcel_id"].unique()
    )
    parcels.update_col_from_series(
        "pct_undev", pd.Series(100, index=occupied_sf), cast=True
    )

    # Build per-nodes-column floor data: {col: (parcel_thr, parcel_rep, reg_avg)}
    form_to_col = {f: col for col, v in btype_form_map.items() for f in v["forms"]}
    # residential parcels below this share of their LA average are lifted to that
    # share of the LA replacement price (1.0 = lift every below-average parcel)
    with open(os.path.join(misc.configs_dir(), "res_developer.yaml")) as f:
        res_dev_cfg = yaml.load(f, Loader=yaml.FullLoader)
    res_floor_share = res_dev_cfg.get("res_price_floor_share", 1.0)
    # sale price of a form relative to the parcel's residential price (forms not listed: 1.0)
    form_price_factors = res_dev_cfg.get("form_price_factors") or {}
    # large areas where the residential floor applies (None = all)
    res_floor_las = res_dev_cfg.get("res_price_floor_las")
    # Detroit floor as a gap share (None = the threshold rule below for Detroit too)
    detroit_gap_share = res_dev_cfg.get("detroit_price_floor_gap_share")
    if detroit_gap_share is not None:
        # above 1 the rule reverses the price order again
        if not (isinstance(detroit_gap_share, (int, float)) and 0 <= detroit_gap_share <= 1):
            raise ValueError("detroit_price_floor_gap_share must be a number in [0, 1], got %r"
                             % (detroit_gap_share,))
        if res_floor_las is not None and 5 not in res_floor_las:
            detroit_gap_share = None  # no floor in Detroit at all
    _floor = {}
    for col, v in btype_form_map.items():
        bld = bldgs[bldgs["building_type_id"].isin(v["btypes"]) & (bldgs[v["price_col"]] > 0)]
        la_avg = bld.groupby("large_area_id")[v["price_col"]].mean()
        reg_avg = float(bld[v["price_col"]].mean()) if len(bld) else 0.0
        if col == "residential":
            # distressed-market treatment: floor LAs below 80% of regional avg;
            # Detroit (LA5) uses Wayne County (LA3) avg as replacement
            la_rep = la_avg.clip(lower=reg_avg * 0.8).copy()
            la_rep[5] = float(la_avg.get(3, reg_avg))
        else:
            la_rep = la_avg.copy()
        share = res_floor_share if col == "residential" else 1.0
        thr = pcl_la_s.map(la_avg) * share
        if col == "residential" and res_floor_las is not None:
            # floor only in the listed large areas (threshold 0 elsewhere)
            thr = thr.where(pcl_la_s.isin(res_floor_las), 0.0)
        _floor[col] = (
            thr,
            pcl_la_s.map(la_rep).fillna(reg_avg) * share,
            reg_avg,
        )

    # log residential floor summary
    thr_res, _, reg_avg_res = _floor["residential"]
    raw_res = parcel_average_price("apartment")
    n_below = (raw_res < thr_res.reindex(raw_res.index)).sum()
    bld_res = bldgs[bldgs["building_type_id"].isin(btype_form_map["residential"]["btypes"]) & (bldgs["sqft_price_res"] > 0)]
    la_avg_res = bld_res.groupby("large_area_id")["sqft_price_res"].mean()
    print(f"  [feasibility] res: {n_below:,} parcels below {res_floor_share:.0%} of LA avg → floored; "
          f"LA5 replacement=${la_avg_res.get(3, reg_avg_res):.0f} (=LA3 avg); "
          f"reg avg=${reg_avg_res:.0f}")
    if form_price_factors:
        print(f"  [feasibility] form price factors: {form_price_factors}")
    if res_floor_las is not None:
        print(f"  [feasibility] residential floor only in large areas {res_floor_las}")
    if detroit_gap_share is not None:
        print(f"  [feasibility] Detroit floor: price + {detroit_gap_share} x gap to "
              f"${res_floor_share * la_avg_res.get(3, reg_avg_res):.0f} (no threshold)")

    def _price_with_floor(use):
        prices = parcel_average_price(use)
        col = form_to_col.get(use, use)
        if col not in _floor:
            return prices
        thr, rep, reg_avg = _floor[col]
        rep = rep.reindex(prices.index, fill_value=reg_avg)
        floored = prices.where(prices >= thr.reindex(prices.index), rep)
        if col == "residential" and detroit_gap_share is not None:
            detroit = (pcl_la_s.reindex(prices.index) == 5).to_numpy()
            floored = floored.where(
                ~detroit, res_capacity.gap_floor_price(prices, rep, detroit_gap_share))
        return floored * form_price_factors.get(use, 1.0)

    parcel_utils.run_feasibility(
        parcels,
        _price_with_floor,
        variables.parcel_is_allowed_2055,
        cfg="proforma.yaml",
        modify_costs=cost_shifter_callback,
        # land phasing: the pro forma sees one phase of land and no building purchase on
        # phased parcels; the parcels table (read by HLCM) keeps the real values
        # (land_phased: read by the proforma.yaml parcel_filter)
        site_overrides={"parcel_size": parcels.dev_parcel_size,
                        "land_cost": parcels.dev_land_cost,
                        "land_phased": parcels.land_phased},
    )
    feasibility = orca.get_table("feasibility").to_frame()
    # MCD feasibility
    for mcdid, df in parcels.semmcd.to_frame().groupby("semmcd"):
        orca.add_table(
            "feasibility_" + str(mcdid), feasibility[feasibility.index.isin(df.index)]
        )
    # large_area feasibility
    for lid, df in parcels.large_area_id.to_frame().groupby("large_area_id"):
        orca.add_table(
            "feasibility_" + str(lid), feasibility[feasibility.index.isin(df.index)]
        )
    # city feasibility for nonres developer model
    for cid, df in parcels.city_id.to_frame().groupby("city_id"):
        orca.add_table(
            "feasibility_city_" + str(int(cid)),
            feasibility[feasibility.index.isin(df.index)],
        )


def impr_value_rates():
    """Improvement value per building sqft, for assessing newly built buildings.

    Fallback order: (city_id, building_type_id) -> building_type_id -> region.
    """
    if orca.is_injectable("impr_value_rates_cache"):
        return orca.get_injectable("impr_value_rates_cache")

    b = orca.get_table("buildings").to_frame(
        ["city_id", "building_type_id", "improvement_value",
         "residential_units", "sqft_per_unit", "non_residential_sqft"]
    )
    sqft = (b.residential_units.astype("int64") * b.sqft_per_unit.astype("int64")
            + b.non_residential_sqft)
    rate = (b.improvement_value / sqft.where(sqft > 0)).replace([np.inf, -np.inf], np.nan)
    rate = rate.where(rate > 0)
    df = pd.DataFrame({"city_id": b.city_id,
                       "building_type_id": b.building_type_id,
                       "rate": rate}).dropna()
    # A cell with a handful of buildings produces a rate that is not
    # representative of its type -- a 3-building hotel cell came out at
    # $8/sqft against $96/sqft for office -- so a cell has to be populated
    # before it is trusted, otherwise the broader median stands in.
    min_n = 5
    g = df.groupby(["city_id", "building_type_id"]).rate.agg(["median", "size"])
    gb = df.groupby("building_type_id").rate.agg(["median", "size"])
    rates = {
        "city_btype": g.loc[g["size"] >= min_n, "median"],
        "btype": gb.loc[gb["size"] >= min_n, "median"],
        "overall": float(df.rate.median()),
    }
    orca.add_injectable("impr_value_rates_cache", rates)
    print("  [improvement_value] rates from {:,} buildings: region median "
          "${:.2f}/sqft, {:,} of {:,} city x type cells and {:,} of {:,} type "
          "medians above n={}".format(
              len(df), rates["overall"], len(rates["city_btype"]), len(g),
              len(rates["btype"]), len(gb), min_n))
    return rates


def assign_new_building_improvement_value(df):
    """Assess newly created buildings on the same basis as the input data.
    """
    if len(df) == 0:
        return df
    rates = impr_value_rates()
    units = df["residential_units"] if "residential_units" in df else 0
    per_unit = df["sqft_per_unit"] if "sqft_per_unit" in df else 0
    nonres = df["non_residential_sqft"] if "non_residential_sqft" in df else 0
    sqft = (units * per_unit + nonres)

    key = pd.MultiIndex.from_arrays([df["city_id"], df["building_type_id"]])
    r = pd.Series(rates["city_btype"].reindex(key).to_numpy(), index=df.index)
    ref = df["building_type_id"].map(rates["btype"]).fillna(rates["overall"])
    r = r.fillna(ref)
    r = r.clip(lower=ref * 0.25, upper=ref * 4.0)
    df["improvement_value"] = (
        pd.Series(sqft, index=df.index).clip(lower=0) * r
    ).fillna(0).round()
    return df


def sync_parcel_improvement_values():
    """Carry simulated construction and demolition into parcels.bldgimprval.
    """
    parcels = orca.get_table("parcels")
    b = orca.get_table("buildings").to_frame(["parcel_id", "improvement_value"])
    cur = b.groupby("parcel_id").improvement_value.sum()

    if not orca.is_injectable("parcel_impr_shares"):
        orca.add_injectable("parcel_impr_shares", cur)
        return

    prev = orca.get_injectable("parcel_impr_shares")
    orca.add_injectable("parcel_impr_shares", cur)

    idx = cur.index.union(prev.index)
    delta = cur.reindex(idx, fill_value=0) - prev.reindex(idx, fill_value=0)
    delta = delta[delta.abs() >= 1]
    delta = delta[delta.index.isin(parcels.index)]
    if len(delta) == 0:
        return

    prior = parcels.bldgimprval.reindex(delta.index).fillna(0)
    updated = (prior + delta).clip(lower=0, upper=np.iinfo("int32").max).round()
    parcels.update_col_from_series("bldgimprval", updated, cast=True)
    print("  [improvement_value] bldgimprval updated on {:,} parcels "
          "({:,} up, {:,} down), net ${:,.0f}".format(
              len(delta), (delta > 0).sum(), (delta < 0).sum(), delta.sum()))


def add_extra_columns_nonres(df):
    # type: (pd.DataFrame) -> pd.DataFrame
    for col in [
        "market_value",
        "improvement_value",
        "land_area",
        "tax_exempt",
        "sqft_price_nonres",
        "sqft_price_res",
        "sqft_per_unit",
        # "hu_filter",
        "event_id",
        "sp_filter",
        "mcd_model_quota",
    ]:
        df[col] = 0
    # new buildings carry no tenure split of their own; split units by the
    # base-year owner share of the same building type
    if {"residential_units", "building_type_id"}.issubset(df.columns):
        share = df["building_type_id"].map(orca.get_injectable("btype_owner_share")).fillna(0)
        df["owner_units"] = (df["residential_units"] * share).round().astype(int)
    else:
        df["owner_units"] = 0
    # full project size; phased developer projects deliver it over several years
    df["planned_units"] = df["residential_units"] if "residential_units" in df.columns else 0
    df["year_built"] = orca.get_injectable("year")
    df["city_id"] = misc.reindex(orca.get_table("parcels").city_id, df.parcel_id)
    # task 2b: assign each new building a MAZ. Non-crossing parcels -> the parcel's
    # dominant MAZ; crossing parcels -> an area-weighted draw among the parcel's MAZ
    # portions. TAZ is then DERIVED from the drawn MAZ (a crossing parcel can span TAZs,
    # so zone_id must follow the drawn MAZ, not the parcel's dominant zone). The stored
    # maz_id is honored by the buildings.maz_id column (a stored draw wins there).
    df["maz_id"] = assign_new_building_maz(df)
    micro_zones = orca.get_table("micro_zones").to_frame(["zone_id"])
    df["zone_id"] = df["maz_id"].map(micro_zones.zone_id)
    # calculate new building impr value
    df = assign_new_building_improvement_value(df)
    return df.fillna(0)


def assign_new_building_maz(new_buildings):
    """Assign a MAZ to each newly created building (task 2b).

    Non-crossing parcels: inherit the parcel's dominant MAZ.
    Crossing parcels: one area-weighted draw per building among the parcel's MAZ
    portions (weights = parcel_maz_crossing_shares.share, sum to 1 per parcel). One MAZ
    per building (a draw, not a fractional split) preserves the one-zone-per-building
    contract and is correct in expectation across many buildings. Uses the run's seeded
    RNG stream so the assignment is reproducible.
    """
    parcel_maz = orca.get_table("parcels").maz_id
    # pandas 3 rejects assigning NumPy's int64 choice output into the int16
    # parcel MAZ series, even when an individual draw fits that dtype.
    maz = misc.reindex(parcel_maz, new_buildings.parcel_id).astype("int64")

    cs = orca.get_table("parcel_maz_crossing_shares").to_frame(
        ["parcel_id", "maz_id", "share"])
    crossing = new_buildings["parcel_id"].isin(cs["parcel_id"].unique())
    if crossing.any():
        rng = utils.get_rng("assign_new_building_maz", orca.get_injectable("year"))
        opts = {pid: g for pid, g in cs.groupby("parcel_id")}
        for pid, blds in new_buildings.loc[crossing.values].groupby("parcel_id"):
            o = opts[pid]
            maz.loc[blds.index] = rng.choice(
                o["maz_id"].values, size=len(blds), p=o["share"].values)
    return maz.astype("int64")


def _res_phasing_cfg():
    with open(os.path.join(misc.configs_dir(), "res_developer.yaml")) as f:
        return phasing.phasing_cfg(yaml.load(f, Loader=yaml.FullLoader))


def _owner_units(units, building_type_id):
    share = pd.Series(building_type_id).map(orca.get_injectable("btype_owner_share")).fillna(0).values
    return np.round(np.asarray(units) * share).astype(int)


def add_phased_res_columns(df):
    """add_extra_columns_res for developer buildings, with phased delivery: a large
    project delivers only its first phase now (planned_units keeps the full size)."""
    df = add_extra_columns_res(df)
    cfg = _res_phasing_cfg()
    if cfg["enabled"] and len(df):
        df["residential_units"] = phasing.next_delivery(df["planned_units"], 0, df["building_type_id"], cfg)
        df["owner_units"] = _owner_units(df["residential_units"], df["building_type_id"])
    return df


@orca.step()
def deliver_phased_units(buildings):
    """Deliver this year's phase of unfinished developer projects (planned_units)."""
    cfg = _res_phasing_cfg()
    if not cfg["enabled"] or "planned_units" not in buildings.local_columns:
        return
    b = buildings.to_frame(["residential_units", "planned_units", "building_type_id",
                            "owner_units", "market_value", "improvement_value"])
    b = b[b.planned_units > b.residential_units]
    if len(b) == 0:
        return
    add = phasing.next_delivery(b.planned_units, b.residential_units, b.building_type_id, cfg)
    units = b.residential_units + add
    grow = units / b.residential_units.clip(lower=1)  # keep value per unit
    buildings.update_col_from_series("residential_units", units, cast=True)
    buildings.update_col_from_series("owner_units",
                                     pd.Series(_owner_units(units, b.building_type_id), index=b.index), cast=True)
    buildings.update_col_from_series("market_value", (b.market_value * grow).round(), cast=True)
    buildings.update_col_from_series("improvement_value", (b.improvement_value * grow).round(), cast=True)
    print(f"deliver_phased_units: {int(add.sum()):,} units in {len(b):,} unfinished projects "
          f"({int((b.planned_units - units).sum()):,} units still pending)")


def add_extra_columns_res(df:pd.DataFrame) -> pd.DataFrame:
    """
    Add extra columns to a DataFrame containing residential property information.

    Parameters:
    df (pd.DataFrame): Input DataFrame containing residential property information.

    Returns:
    pd.DataFrame: DataFrame with added extra columns and calculated values.
    """
    # add nonres columns
    df = add_extra_columns_nonres(df)

    # add sqft_per_units
    if "ave_unit_size" in df.columns:
        df["sqft_per_unit"] = df["ave_unit_size"]
    elif ("res_sqft" in df.columns) & ("residential_units" in df.columns):
        # some event rows carry res_sqft with 0 units (e.g. parking structures);
        # dividing by 0 gives inf, which survives fillna and breaks later int casts
        units_safe = df["residential_units"].where(df["residential_units"] > 0)
        df["sqft_per_unit"] = (df["res_sqft"] / units_safe).fillna(0)
    else:
        df["sqft_per_unit"] = misc.reindex(
            orca.get_table("parcels").ave_unit_size, df.parcel_id
        )

    # github issue #31
    # generating default `mcd_model_quota` as the same as the `residential_units`
    # df["mcd_model_quota"] = df["residential_units"]

    # set default mcd quota to 0
    df["mcd_model_quota"] = 0

    # sqft_per_unit is known now, so re-assess with the residential sqft included
    df = assign_new_building_improvement_value(df)

    return df.fillna(0)


# Each proforma form maps 1:1 to a building_type_id — no stochastic sampling needed.
def probable_type(row):
    """Return building_type_id for a new building — direct lookup from form_to_btype."""
    form = row["form"]
    return orca.get_injectable("form_to_btype")[form][0]


def build_parcel_selection_features(parcels_df, buildings_df, zones_df, year,
                                    lookback_years=7):
    """Compute derived parcel-level features for developer site selection scoring.

    Matches the feature engineering in scripts/estimation/estimate_developer_selection.py so that
    simulation-time scoring is consistent with estimation.

    Parameters
    ----------
    parcels_df   : parcel DataFrame with zone_id, census_bg_id, recent_mover_rate,
                   and walk-distance amenity columns
    buildings_df : buildings DataFrame with parcel_id, year_built, residential_units
    zones_df     : zones DataFrame with percent_vacant_residential_units,
                   jobs_within_30_min, transit_jobs_30min
    year         : current simulation year (used for lookback window)

    Returns
    -------
    DataFrame indexed by parcel_id with columns:
        local_vacancy, development_momentum, accessibility_composite, recent_mover_rate
    """
    def _get(df, col):
        return df[col] if col in df.columns else pd.Series(np.nan, index=df.index)

    def _norm(s):
        s = s.fillna(s.median() if not s.isna().all() else 0.0)
        mn, mx = s.min(), s.max()
        if mx == mn:
            return pd.Series(0.0, index=s.index)
        return (s - mn) / (mx - mn)

    feat = pd.DataFrame(index=parcels_df.index)

    # local_vacancy: zone-level pct vacant residential units
    if "zone_id" in parcels_df.columns and "percent_vacant_residential_units" in zones_df.columns:
        feat["local_vacancy"] = parcels_df["zone_id"].map(
            zones_df["percent_vacant_residential_units"]
        )
    else:
        feat["local_vacancy"] = np.nan

    # development_momentum: annualised recent residential units per block group
    lookback_year = year - lookback_years
    recent_res = buildings_df[
        (buildings_df["year_built"] >= lookback_year) &
        (buildings_df["residential_units"] > 0)
    ]
    if "census_bg_id" in parcels_df.columns:
        recent_with_bg = recent_res.join(
            parcels_df[["census_bg_id"]], on="parcel_id", how="left"
        )
        bg_rate = (
            recent_with_bg.groupby("census_bg_id")["residential_units"].sum()
            / max(lookback_years, 1)
        )
        feat["development_momentum"] = (
            parcels_df["census_bg_id"].map(bg_rate).fillna(0)
        )
    else:
        feat["development_momentum"] = np.nan

    # accessibility_composite: weighted combo of drive/transit jobs and walk distances
    if "zone_id" in parcels_df.columns:
        drive_jobs   = parcels_df["zone_id"].map(_get(zones_df, "jobs_within_30_min"))
        transit_jobs = parcels_df["zone_id"].map(_get(zones_df, "transit_jobs_30min"))
    else:
        drive_jobs   = pd.Series(np.nan, index=parcels_df.index)
        transit_jobs = pd.Series(np.nan, index=parcels_df.index)

    feat["accessibility_composite"] = (
        0.35 * _norm(drive_jobs)
      + 0.20 * _norm(transit_jobs)
      - 0.20 * _norm(_get(parcels_df, "grocery_stores_walk_near_max90"))
      - 0.15 * _norm(_get(parcels_df, "fixed_route_bus_walk_near_max90"))
      - 0.10 * _norm(_get(parcels_df, "schools_k8_walk_near_max90"))
    )

    # recent_mover_rate
    feat["recent_mover_rate"] = _get(parcels_df, "recent_mover_rate")

    # log_parcel_sqft
    if "parcel_sqft" in parcels_df.columns:
        feat["log_parcel_sqft"] = np.log1p(parcels_df["parcel_sqft"].clip(lower=0))
    else:
        feat["log_parcel_sqft"] = np.nan

    # bldg_impr_land_ratio: improvement value / land value (low → underutilised)
    if "bldgimprval" in parcels_df.columns and "landvalue" in parcels_df.columns:
        land = parcels_df["landvalue"].clip(lower=1)
        feat["bldg_impr_land_ratio"] = (parcels_df["bldgimprval"] / land).clip(upper=20)
    else:
        feat["bldg_impr_land_ratio"] = np.nan

    # land_use_type_id: pass-through for per-LUT model dispatch
    feat["land_use_type_id"] = _get(parcels_df, "land_use_type_id")

    return feat


def _proposal_parcel_ids(df):
    """Parcel id of each proposal row: the parcel_id column if present, else the index."""
    return df["parcel_id"].to_numpy() if "parcel_id" in df.columns else df.index.to_numpy()


def _score_with_model(feasibility, model_entry, parcel_features_df):
    """Score a feasibility slice using one serialised logistic regression model.

    Returns a pd.Series of selection probabilities (softmax of linear utility).
    """
    feature_cols = model_entry["features"]
    coef_arr     = np.array(model_entry["coef"])
    intercept    = float(model_entry["intercept"])
    mean_arr     = np.array(model_entry["scaler_mean"])
    std_arr      = np.array(model_entry["scaler_std"])

    # keep_suboptimal proposals carry parcel_id as a column over a RangeIndex
    pids = _proposal_parcel_ids(feasibility)
    feat = parcel_features_df.reindex(index=pids, columns=feature_cols).fillna(0.0)
    X_sc = (feat.values.astype(float) - mean_arr) / np.where(std_arr > 0, std_arr, 1.0)
    utility = X_sc.dot(coef_arr) + intercept
    u_shifted = utility - utility.max()
    exp_u = np.exp(u_shifted)
    return pd.Series(exp_u / exp_u.sum(), index=feasibility.index)


def city_households_for_developer(hh_large_area, city_to_la, snapshot, trend=None,
                                  share=None, band=0):
    """Households per city for the residential developer's vacancy gap.

    At developer time, households added by transition (and movers) are unplaced
    and have no city, so counting placed households understates demand. Start
    from the city counts placed before transition (`snapshot`), add each city's
    trend, and spread the rest of each large area's change since then across
    its cities by `share`. Large-area totals equal the current count.

    Parameters
    ----------
    hh_large_area : pd.Series
        large_area_id of every current household, placed or not.
    city_to_la : pd.Series
        large_area_id indexed by city_id.
    snapshot : pd.Series
        Placed household count indexed by city_id.
    trend : pd.Series, optional
        Expected yearly household change indexed by city_id (0 if omitted).
    share : pd.Series, optional
        Share of its large area's change each city takes, indexed by city_id;
        renormalized within each large area, and the live snapshot share where a
        large area has none. Omitted: the live snapshot share (see city_base_share).
    band : float, optional
        Hold each city within this fraction of its base-share level (see
        city_demand_cap). 0 or missing: the live level, uncapped.

    Returns
    -------
    pd.Series of (fractional) household counts indexed by city_id.
    """
    la = city_to_la.reindex(snapshot.index)
    snap_la = snapshot.groupby(la).sum()
    la_now = hh_large_area.value_counts().reindex(snap_la.index, fill_value=0)
    trend = (pd.Series(0.0, index=snapshot.index) if trend is None
             else trend.reindex(snapshot.index, fill_value=0.0))
    rest = la_now - snap_la - trend.groupby(la).sum()
    live_share = snapshot / la.map(snap_la)
    if share is None:
        share = live_share
    else:
        share = share.reindex(snapshot.index).fillna(0.0)
        tot = la.map(share.groupby(la).sum())
        share = (share / tot).where(tot > 0, live_share)
    out = snapshot + trend + share * la.map(rest)
    if not band:
        return out
    return city_demand_cap(share * la.map(la_now), out, city_to_la, band)


def city_demand_cap(base, live, city_to_la, band):
    """Hold the developer's expected households within `band` of the base-share level.

    `live` carries the loop the vacancy gap feeds back on: households placed in a
    city raise its own demand the next year, and nothing pushes them out again.
    `base` is the same year without that loop - the frozen share of the large
    area's current total - so clipping the deviation leaves ordinary divergence
    alone and only bites a runaway. Clipped households return to the cities of the
    same large area that still have room, keeping large-area totals; where every
    city sits at the band they cannot be kept. A city with no base households is
    left uncapped rather than pinned at zero.

    Parameters
    ----------
    base : pd.Series
        Loop-free household level per city.
    live : pd.Series
        Level the developer would use, indexed like `base`.
    city_to_la : pd.Series
        large_area_id indexed by city_id.
    band : float
        Fraction of `base` a city may deviate by. 0 returns `live` unchanged.

    Returns
    -------
    pd.Series of (fractional) household counts indexed by city_id.
    """
    if not band:
        return live
    la = city_to_la.reindex(live.index)
    base = base.reindex(live.index).fillna(0.0)
    on = base > 0
    if not on.any():
        return live
    lb, cap = la[on], band * base[on]
    raw = live[on] - base[on]
    want = raw.groupby(lb).sum()
    dev = raw.clip(-cap, cap)
    for _ in range(10):
        left = lb.map(want - dev.groupby(lb).sum())
        if left.abs().max() < 1e-6:
            break
        room = pd.Series(np.where(left > 0, cap - dev, dev + cap),
                         index=dev.index).clip(lower=0)
        tot = lb.map(room.groupby(lb).sum())
        dev = (dev + (left * room / tot).where(tot > 0, 0.0)).clip(-cap, cap)
    out = live.astype(float).copy()
    out[on] = base[on] + dev
    return out


def city_base_share(snapshot, city_to_la):
    """Each city's share of its large area's households, frozen at the first call.

    The developer spreads a large area's yearly change over its cities by this
    share. Taken on the live snapshot it rises wherever the model has already
    placed households, so a city the developer built in last year asks for more
    this year - the feedback city_excess_momentum is written to avoid. Frozen, the
    structural split stays at the base year and divergence is left to the trend.
    A run resumed from a checkpoint freezes it at the checkpoint snapshot.
    """
    sh = (orca.get_injectable("city_base_hh_share")
          if orca.is_injectable("city_base_hh_share") else None)
    if sh is None:
        la = city_to_la.reindex(snapshot.index)
        sh = (snapshot / la.map(snapshot.groupby(la).sum())).fillna(0.0)
        orca.add_injectable("city_base_hh_share", sh)
    return sh


def city_share_cap(units_by_city, city_to_la, band):
    """Units a city may hold before the developer stops adding to it.

    Since the mover term was dropped the vacancy gap alone spreads a large area's
    capped construction over its cities, and it is self-reinforcing: units built
    get filled, which raises the city's households, which reopens the gap. This
    holds a city's share of its large area's stock within `band` of the share it
    started with. None when band is 0 or missing.
    """
    if not band:
        return None
    base = (orca.get_injectable("city_base_units")
            if orca.is_injectable("city_base_units") else None)
    if base is None:
        base = units_by_city.copy()
        orca.add_injectable("city_base_units", base)
    base = base.reindex(units_by_city.index).fillna(0.0)
    la = city_to_la.reindex(units_by_city.index)
    share = (base / la.map(base.groupby(la).sum())).fillna(0.0)
    la_now = la.map(units_by_city.groupby(la).sum())
    # never below the stock it started with, so a city whose large area is shrinking
    # can still replace what it loses. A city with no base-year stock has no share to
    # hold and is left uncapped, or it could never build at all.
    cap = np.maximum(share * (1.0 + band) * la_now, base)
    return cap.where(base > 0)


def city_excess_momentum(year, snapshot, city_to_la, fade):
    """Each city's yearly household change above its large-area share, fading over time.

    Set once, at the first call, from observed history: the 2020 households
    (configs/households_by_city_2020.csv) and this snapshot (the base-year
    households). Excess = city change per year - its 2020 share of the large
    area's change per year, so it sums to 0 in each large area. Later years
    return excess * fade ** (year - (first year - 1)); the simulated households
    never renew it, so a city's own simulated growth cannot feed its demand.
    A resumed run reads the first run's state from the checkpoint (resume_state.py); a
    checkpoint without it sets the state from the checkpoint snapshot.
    """
    state = (orca.get_injectable("city_excess_momentum")
             if orca.is_injectable("city_excess_momentum") else None)
    if state is None:
        state = resume_state.momentum()  # a resumed run continues the first run's
        if state is not None:
            orca.add_injectable("city_excess_momentum", state)
            resume_state.save_momentum(state)
    if state is None:
        hh_2020 = pd.read_csv(
            os.path.join(misc.configs_dir(), "households_by_city_2020.csv"), index_col="city_id"
        )["households"].reindex(snapshot.index).fillna(snapshot)
        span = (year - 1) - 2020
        la = city_to_la.reindex(snapshot.index)
        la_change = (snapshot.groupby(la).sum() - hh_2020.groupby(la).sum()) / span
        share = hh_2020 / la.map(hh_2020.groupby(la).sum())
        excess = (snapshot - hh_2020) / span - share * la.map(la_change)
        state = (year - 1, excess.fillna(0.0))
        orca.add_injectable("city_excess_momentum", state)
        resume_state.save_momentum(state)
    origin, excess = state
    return excess.reindex(snapshot.index, fill_value=0.0) * fade ** (year - origin)


def compute_demo_rebuild_boost(parcels, year, boost, decay, window, scheduled_factor=1.0):
    """Time-decayed site-selection boost for orphaned demolished SF parcels.

    Eligible parcels are SF-zoned (land_use_type_id == 11) residential lots that were
    demolished within `window` years, are currently empty, and have no future
    events_addition entry to rebuild them.  Weight = boost * decay^(years_since_demo),
    so a lot just demolished ranks highest and priority fades over the window — mirroring
    real tear-down/rebuild timing.

    Parcels whose demolition came from a scheduled event (a planned teardown for
    redevelopment) are prioritised over random-attrition demolitions: while they remain
    unbuilt, their weight is multiplied by `scheduled_factor`.

    Parameters
    ----------
    parcels : orca.DataFrameWrapper
        Parcels table; provides `land_use_type_id` for the SF (== 11) filter.
    year : int
        Current simulation year.
    boost : float
        Peak multiplier applied in the year of demolition (age 0).
    decay : float
        Per-year decay factor in [0, 1]; weight = boost * decay^years_since_demo.
    window : int
        Number of years a demolished parcel stays eligible for the boost.
    scheduled_factor : float, default 1.0
        Extra multiplier for parcels demolished by a scheduled event.

    Returns
    -------
    pd.Series
        float multiplier indexed by parcel_id (int); empty Series if nothing to boost.
    """
    empty = pd.Series(dtype=float)
    if not orca.is_table("dropped_buildings"):
        return empty
    db = orca.get_table("dropped_buildings").to_frame(
        ["parcel_id", "year_demo", "residential_units", "step"]
    )
    lut = parcels.to_frame(["land_use_type_id"])["land_use_type_id"]
    demo = db[
        (db["residential_units"] > 0)
        & (db["year_demo"] >= year - window)
        & (db["parcel_id"].map(lut) == 11)
    ]
    if len(demo) == 0:
        return empty
    # most-recent demolition per parcel drives the decay
    demo_year = demo.groupby("parcel_id")["year_demo"].max()
    # flag parcels that had a scheduled (planned) demolition — prioritised over random
    scheduled_pids = set(
        demo.loc[demo["step"] == "scheduled_demolition_events", "parcel_id"]
    )
    # currently empty: drop parcels that hold a building now (incl. already rebuilt)
    occupied = set(orca.get_table("buildings").to_frame(["parcel_id"])["parcel_id"])
    demo_year = demo_year[~demo_year.index.isin(occupied)]
    # no future scheduled event: the events pipeline will rebuild those, skip them
    if orca.is_table("events_addition"):
        ea = orca.get_table("events_addition").to_frame(["parcel_id", "year_built"])
        future_evt = set(ea.loc[ea["year_built"] > year, "parcel_id"])
        demo_year = demo_year[~demo_year.index.isin(future_evt)]
    if len(demo_year) == 0:
        return empty
    age = (year - demo_year).clip(lower=0)
    weight = boost * (decay ** age)
    # lift scheduled-demolition parcels above random-attrition ones
    sched_mask = weight.index.isin(scheduled_pids)
    weight[sched_mask] *= scheduled_factor
    return weight


def make_res_selection_func(lut_models, parcel_features_df, demo_boost=None, demo_max_share=0.5):
    """Return a custom_selection_func closure for residential developer site selection.

    Uses per-LUT logistic regression coefficients estimated from revealed developer
    choices.  Each parcel is scored by the model trained on its land_use_type_id;
    LUTs without a dedicated model fall back to the pooled model.

    Parameters
    ----------
    lut_models : dict
        Content of the "residential" key from developer_selection_coefs.yaml.
        Keys: "fallback" (always present) and integer LUT IDs for active LUTs.
    parcel_features_df : pd.DataFrame
        Pre-loaded parcel-level feature columns (index = parcel_id).
        Must include "land_use_type_id" for per-LUT dispatch.
    demo_boost : pd.Series or None
        Optional multiplier (index = parcel_id) applied to selection probabilities to
        prioritise orphaned demolished SF parcels.  See compute_demo_rebuild_boost.
    demo_max_share : float
        Cap on the combined post-boost probability mass of boosted parcels, so they
        cannot starve normal demand-driven development.
    """
    fallback = lut_models["fallback"]
    per_lut  = {k: v for k, v in lut_models.items() if k != "fallback"}

    def score(dev, df, p, target_units):
        """custom_selection_func signature: (Developer, df, p, target_units) → build_idx."""
        from developer import proposal_select

        probs = pd.Series(0.0, index=df.index)
        pids = _proposal_parcel_ids(df)

        if "land_use_type_id" in parcel_features_df.columns and per_lut:
            lut_col = pd.Series(
                parcel_features_df["land_use_type_id"].reindex(pids).to_numpy(), index=df.index
            )
            for lut_id, grp_idx in lut_col.groupby(lut_col).groups.items():
                model_entry = per_lut.get(int(lut_id), fallback)
                slice_probs = _score_with_model(df.loc[grp_idx], model_entry, parcel_features_df)
                probs.loc[grp_idx] = slice_probs.values
        else:
            probs = _score_with_model(df, fallback, parcel_features_df)

        p_arr = probs.values.astype(float)

        # Time-decayed rebuild priority for orphaned demolished SF parcels
        boosted = None
        if demo_boost is not None and len(demo_boost):
            mult = demo_boost.reindex(pids).fillna(1.0).values
            p_arr = p_arr * mult
            boosted = mult > 1.0

        # Re-normalise to a numpy array that sums to exactly 1.0
        p_arr = np.clip(p_arr, 0.0, None)
        total = p_arr.sum()
        if total > 0:
            p_arr /= total
        else:
            p_arr = np.ones(len(p_arr)) / len(p_arr)

        # Cap boosted parcels' combined mass so they can't dominate the whole MCD
        if boosted is not None and boosted.any():
            demo_mass = p_arr[boosted].sum()
            other_mass = 1.0 - demo_mass
            if demo_mass > demo_max_share and other_mass > 0:
                p_arr[boosted]  *= demo_max_share / demo_mass
                p_arr[~boosted] *= (1.0 - demo_max_share) / other_mass

        # Correct any floating-point residual so np.random.choice is satisfied
        p_arr[-1] += 1.0 - p_arr.sum()

        # deduping proposals feasibility emits per parcel
        p_ser = pd.Series(p_arr, index=df.index)
        tol = getattr(dev, "target_overshoot_tolerance", None)
        build_idx = proposal_select.weighted_random_choice_multiparcel(df, p_ser, target_units, tol)
        # cap the result: proposal_select's fallback (smallest *sampled* proposal) can still be huge
        tol = proposal_select.DEFAULT_OVERSHOOT_TOLERANCE if tol is None else tol
        return phasing.limit_selection(build_idx, df.net_units, target_units, tol)

    return score


def _calculate_pct_undev(parcels, parcels_idx_to_update, year):
    """
    get realistic pct_undev coverage
    """
    if not parcels_idx_to_update:
        return
    bldgs = orca.get_table("buildings").to_frame(
        ["parcel_id", "residential_units", "sqft_per_unit",
         "non_residential_sqft", "stories", "year_built",
         "planned_units", "building_type_id"]
    )
    new_b = bldgs[
        (bldgs["year_built"] == year) &
        (bldgs["parcel_id"].isin(parcels_idx_to_update))
    ].copy()
    if len(new_b) == 0:
        return
    new_b["building_sqft"] = (
        new_b["residential_units"].astype("int64")
        * new_b["sqft_per_unit"].astype("int64")
        + new_b["non_residential_sqft"]
    )
    new_b["footprint"] = new_b["building_sqft"] / new_b["stories"].clip(lower=1)
    # phased parcels: the land of the full project at the density of recent subdivisions
    phased = parcels.land_phased.reindex(new_b["parcel_id"]).values
    if phased.any():
        land = phasing.land_used_sqft(new_b["planned_units"], new_b["building_type_id"],
                                      orca.get_injectable("land_phasing_cfg"))
        new_b["footprint"] = new_b["footprint"].where(~(phased & ~np.isnan(land)), land)
    coverage = (
        new_b.groupby("parcel_id")["footprint"].sum()
        / parcels.parcel_sqft.reindex(new_b["parcel_id"].unique())
        * 100
    ).clip(0, 100)
    current_pct = parcels.pct_undev.reindex(coverage.index)
    new_pct = (current_pct + coverage).clip(0, 100).astype("int16")
    parcels.update_col_from_series("pct_undev", new_pct, cast=True)


def _label_developer_removals():
    """Label buildings the developer removed this year (redevelopment).

    urbansim_parcels adds them to dropped_buildings without a step, so they
    could not be told apart from demolitions in the outputs.
    """
    if not orca.is_table("dropped_buildings"):
        return
    d = orca.get_table("dropped_buildings").local.copy()
    if "step" not in d.columns:
        d["step"] = np.nan
    new = d["year_demo"].eq(orca.get_injectable("year")) & d["step"].isna()
    if new.any():
        d["step"] = d["step"].astype(object)
        d.loc[new, "step"] = "developer_redevelopment"
        orca.add_table("dropped_buildings", d)


def _land_phase_ok(f, net, parcel_size):
    """phasing.phase_proposal_ok for the feasibility rows f (index = parcel_id)."""
    phased = orca.get_table("parcels").land_phased.reindex(f.index, fill_value=False).values
    if not phased.any() or "form" not in f.columns:
        return np.ones(len(f), bool)
    form_to_btype = orca.get_injectable("form_to_btype")
    btype = f["form"].map(lambda x: form_to_btype[x][0]).values
    return phasing.phase_proposal_ok(net, btype, phased, parcel_size.reindex(f.index).values,
                                     orca.get_injectable("land_phasing_cfg"))


def run_developer(
    target_units,
    geoid,
    forms,
    buildings,
    supply_fname,
    parcel_size,
    ave_unit_size,
    current_units,
    cfg,
    add_more_columns_callback=None,
    unplace_agents=("households", "jobs"),
    profit_to_prob_func=None,
    custom_selection_func=None,
    pipeline=False,
    bldg_sqft_per_job=None,
    overshoot_tolerance=None,
    profit=None,
    exclude_parcels=None,
    record=None,
    min_units_by_form=None,
    funnel=None,
    size_limit=False,
):
    """
    copied form parcel_utils and modified

    profit: None keeps the full feasibility table (earlier behavior). "profitable"
    or "unprofitable" restricts the proposals to `forms` and to max_profit > 0, or
    to the least-loss proposals (about 3x the target); the selection function then
    picks among them by its own score (type-mix quotas).
    exclude_parcels: set of parcels picked by earlier type-mix passes of this city
    and year; skipped and updated (parcels built by events or phasing are not in it).
    record: list; the picked proposals (profit, cost, revenue, sqft) are appended to it.
    min_units_by_form: {form: n}; with profit set, proposals of the form need at least
    n net units (apartments: 5, a multi-family building).
    funnel: list; with profit set, one dict per call is appended: rows, parcels and
    net-unit capacity after each filter (see _funnel_step).
    size_limit: with profit="profitable", also drop proposals larger than target_units
    (+ the overshoot tolerance); the least-loss pass always applies this limit.
    """
    # A zero target is a normal outcome of the vacancy, feasibility, or LA-cap
    # calculations.  Do not call Developer.pick(): it reports this as "no
    # feasible buildings," although no development was requested.
    if target_units <= 0:
        return 0, []

    from developer import develop, proposal_select

    print(f"developing {str(forms)} for geography {geoid}")
    cfg = misc.config(cfg)
    dev = develop.Developer.from_yaml(
        orca.get_table("feasibility_" + str(geoid)).to_frame(),
        forms,
        target_units,
        parcel_size,
        ave_unit_size,
        current_units,
        orca.get_injectable("year"),
        str_or_buffer=cfg,
    )

    # The yaml carries a flat bldg_sqft_per_job (400) that Developer applies to
    # every proposal as job_spaces = non_residential_sqft / bldg_sqft_per_job.
    # Callers that know the building type pass its own rate instead; forms map
    # 1:1 to a building_type_id, so a per-call scalar is exact.
    if bldg_sqft_per_job is not None and bldg_sqft_per_job > 0:
        dev.bldg_sqft_per_job = float(bldg_sqft_per_job)

    # How far a selection may exceed target_units before it stops short.
    # None leaves proposal_select.DEFAULT_OVERSHOOT_TOLERANCE in force.
    if overshoot_tolerance is not None:
        dev.target_overshoot_tolerance = float(overshoot_tolerance)

    print("{:,} feasible buildings before running developer".format(len(dev.feasibility)))

    # weighted_random_choice uses max_profit/parcel_size as probability weights.
    # Zero parcel_size → inf weight; multiple inf → NaN probabilities → crash.
    # Negative/zero max_profit also invalid. Filter both before pick().
    if profit_to_prob_func is None and custom_selection_func is None:
        ps = parcel_size.reindex(dev.feasibility.index).fillna(0)
        dev.feasibility = dev.feasibility[
            (dev.feasibility["max_profit"] > 0) & (ps > 0)
        ]

    # keep_suboptimal tables are long form and pick() ignores `forms`, so filter
    # here; the full table goes back to orca for the next form's pass
    full_feasibility = dev.feasibility
    if profit is None and "form" in dev.feasibility.columns:
        dev.feasibility = dev.feasibility[dev.feasibility["form"].isin(forms)]
    if profit is not None:
        f = dev.feasibility
        fun = {"target": target_units}
        _funnel_step(fun, "all", f)
        if "form" in f.columns:
            f = f[f["form"].isin(forms)]
        if exclude_parcels:
            f = f[~f.index.isin(list(exclude_parcels))]
        f = f[f["max_profit"] > 0] if profit == "profitable" else f[f["max_profit"] <= 0]
        # net units as in Developer.pick (job spaces for the non-residential developer)
        if supply_fname == "job_spaces":
            net = ((f["non_residential_sqft"].values / dev.bldg_sqft_per_job).round()
                   - dev.current_units.reindex(f.index).values)
        else:
            net = res_capacity.net_units(f, dev.ave_unit_size, dev.current_units,
                                         dev.min_unit_size)
        f = f.assign(_net=net)
        _funnel_step(fun, "form_unused_profit", f)
        for form, n in (min_units_by_form or {}).items():
            if "form" in f.columns:
                f = f[(f["form"] != form) | (f["_net"] >= n)]
        _funnel_step(fun, "min_units", f)
        # phased parcels: no project larger than the land phase, none below the type's minimum
        # (the phase rules are in housing units)
        if supply_fname != "job_spaces":
            f = f[_land_phase_ok(f, f["_net"].values, dev.parcel_size)]
        _funnel_step(fun, "land_phase", f)
        if profit == "unprofitable" or size_limit:
            # no proposal larger than the target of the call (+ the overshoot tolerance):
            # one large project must not exceed a small quota. Without this limit the
            # selection fallback builds the smallest proposal, of any size
            tol = dev.target_overshoot_tolerance if overshoot_tolerance is not None else (
                proposal_select.DEFAULT_OVERSHOOT_TOLERANCE)
            f = f[f["_net"] <= target_units * (1.0 + tol)]
            _funnel_step(fun, "size_limit", f)
        if profit == "unprofitable":
            # Developer.pick's own filters first, so the pool counts only buildable rows
            f = f[(f["max_profit_far"] > 0) & (f["_net"] > 0)
                  & (dev.parcel_size.reindex(f.index).values < dev.max_parcel_size)]
            _funnel_step(fun, "pick_filters", f)
            # one variant per parcel, the least loss per sqft; then a pool of about 3x
            # the target in net units. The selection function samples in the pool by its
            # own score, not by loss
            f = f.iloc[np.argsort(-(f["max_profit"] / f["building_sqft"]).values, kind="stable")]
            f = f[~f.index.duplicated(keep="first")]
            _funnel_step(fun, "one_per_parcel", f)
            f = f[f["_net"].cumsum().shift(fill_value=0) < 3 * target_units]
            _funnel_step(fun, "pool", f)
        f = f.drop(columns="_net")
        if funnel is not None:
            funnel.append(fun)
        dev.feasibility = f
        if len(f) == 0:
            # nothing left for this pass (the custom selector cannot take an empty pool)
            orca.add_table("feasibility_" + str(geoid), full_feasibility)
            return 0, []

    new_buildings = dev.pick(profit_to_prob_func, custom_selection_func)
    if profit is None and new_buildings is not None and len(new_buildings):
        # pick() keeps built parcels in a long-form table: drop them for the later calls
        full_feasibility = full_feasibility[~full_feasibility.index.isin(new_buildings.parcel_id)]
    orca.add_table("feasibility_" + str(geoid), full_feasibility)

    if new_buildings is None or len(new_buildings) == 0:
        return 0, []
    if exclude_parcels is not None:
        exclude_parcels.update(new_buildings.parcel_id)
    if record is not None:
        cols = ["parcel_id", "form", "residential_units", "building_sqft", "residential_sqft",
                "non_residential_sqft", "max_profit", "max_profit_far", "total_cost",
                "building_revenue"]
        record.append(new_buildings[[c for c in cols if c in new_buildings.columns]].copy())

    # get the list of parcel_id whose pct_undev need to be updated
    pid_need_updates = [
        pid for pid in new_buildings.parcel_id if pid not in buildings.parcel_id
    ]

    # set default hu_filter to 0
    new_buildings["hu_filter"] = 0

    # a new phase on a phased parcel keeps the earlier phases' buildings; elsewhere
    # the new building replaces the parcel's buildings
    phased = new_buildings.parcel_id.isin(
        orca.get_table("parcels").land_phased.pipe(lambda s: s[s].index))
    pid_need_updates += [pid for pid in new_buildings.parcel_id[phased]
                         if pid not in pid_need_updates]
    for part, remove in ((new_buildings[~phased], True), (new_buildings[phased], False)):
        if len(part):
            # current table: the first call replaces the orca buildings table
            parcel_utils.add_buildings(
                dev.feasibility,
                orca.get_table("buildings"),
                part.copy(),
                probable_type,
                add_more_columns_callback,
                supply_fname,
                remove,
                unplace_agents,
                pipeline,
            )
    _label_developer_removals()
    # calculate spaces_added
    if supply_fname == 'job_spaces':
        spaces_added = new_buildings.job_spaces.sum() - new_buildings.current_units.sum()
    else:
        # default to residential units
        spaces_added = new_buildings.residential_units.sum() - new_buildings.current_units.sum()
    # return the number of units added and the list of parcel_id for updating pct_undev
    return (
        spaces_added,
        pid_need_updates,
    )


def _funnel_step(fun, name, f):
    """Rows, parcels and net-unit capacity (best positive variant per parcel) after a filter."""
    fun["rows_" + name], fun["parcels_" + name] = len(f), f.index.nunique()
    if "_net" in f.columns:
        fun["cap_" + name] = int(f["_net"].clip(lower=0).groupby(level=0).max().sum())


def _append_res_diagnostics(run_dir, tables):
    """Append this year's residential developer diagnostics to <run_dir>/diagnostics/<name>.csv."""
    out_dir = os.path.join(run_dir, "diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    for name, df in tables.items():
        if len(df):
            path = os.path.join(out_dir, name + ".csv")
            df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


@orca.injectable("res_developer_selection_coefs", cache=True)
def res_developer_selection_coefs():
    coef_path = os.path.join(misc.configs_dir(), "developer_selection_coefs.yaml")
    if not os.path.exists(coef_path):
        return None
    with open(coef_path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


@orca.step("residential_developer")
def residential_developer(
    households, parcels, target_res_vacancies_mcd, debug_res_developer, res_forms
):
    """
    Simulate residential development per city in three steps:

    1. Target units for city: the vacancy gap in housing units
         target_raw = households / (1 - target_vacancy) - units
         households = pre-transition snapshot + city excess momentum (fading,
         city_excess_momentum) + share of the rest of the large area's change
         (city_households_for_developer)
       Hard ceiling: feasible_units from pro-forma feasibility.

    2. LA alignment: scale each large_area's city targets so total built
       does not exceed la_max_ratio × LA 7-yr rolling rate.

    3. Site selection: using per-LUT logistic site selection.
    """
    # get current year
    year = orca.get_injectable("year")

    # target vacancies by city_id for current year
    target_vacancies = target_res_vacancies_mcd.to_frame()[str(year)]

    orig_buildings = orca.get_table("buildings").to_frame(
        ["residential_units", "planned_units", "city_id", "building_type_id", "year_built"]
    )
    # units of unfinished phased projects count as supply, so the same demand
    # is not built twice
    orig_buildings["supply_units"] = orig_buildings[["residential_units", "planned_units"]].max(axis=1)

    with open(os.path.join(misc.configs_dir(), "res_developer.yaml")) as f:
        _res_cfg = yaml.load(f, Loader=yaml.FullLoader)
    la_max_ratio         = _res_cfg.get("la_max_ratio", 1.2)
    # minimum of the LA cap, as a share of the LA's base-year build rate
    hist_floor_factor    = _res_cfg.get("hist_floor_factor", 0.5)
    # large areas whose cap uses the fixed base-period rate (default: none)
    la_fixed_rate_las    = set(_res_cfg.get("la_fixed_rate_large_areas") or [])
    # netted LA vacancy gap as a further ceiling (default off)
    _net_cap_cfg         = _res_cfg.get("la_net_gap_cap", {}) or {}
    # defaults reproduce the earlier behavior; res_developer.yaml tunes them down
    la_max_scale         = _res_cfg.get("la_max_scale", la_max_ratio)
    demo_rebuild_boost     = _res_cfg.get("demo_rebuild_boost", 20.0)
    demo_rebuild_decay     = _res_cfg.get("demo_rebuild_decay", 0.6)
    demo_rebuild_window    = _res_cfg.get("demo_rebuild_window", 5)
    demo_rebuild_max_share = _res_cfg.get("demo_rebuild_max_share", 0.5)
    demo_rebuild_sched_factor = _res_cfg.get("demo_rebuild_scheduled_factor", 3.0)
    city_momentum_fade = _res_cfg.get("city_momentum_fade", 0.8)
    # how far a city's share of its large area's housing stock may drift from the
    # share it started with (city_share_cap); 0 disables the cap
    city_share_band = _res_cfg.get("city_share_band", 0.15)
    city_demand_band = _res_cfg.get("city_demand_band", 0)
    lookback_year = year - 7

    base_year  = orca.get_injectable("base_year")

    # rebuild-priority weight for orphaned demolished SF parcels
    recent_demo_boost = compute_demo_rebuild_boost(
        parcels, year, demo_rebuild_boost, demo_rebuild_decay, demo_rebuild_window,
        demo_rebuild_sched_factor
    )
    print(f"  Rebuild priority: boosting {len(recent_demo_boost):,} orphaned demolished SF parcels")

    # build site-selection func from estimated coefs; fall back to profit-rank if missing
    _coefs = orca.get_injectable("res_developer_selection_coefs")
    custom_sel_func = None
    if _coefs and "residential" in _coefs:
        _rawp = orca.get_table("parcels").to_frame([
            "zone_id", "census_bg_id", "recent_mover_rate",
            "grocery_stores_walk_near_max90", "fixed_route_bus_walk_near_max90",
            "schools_k8_walk_near_max90", "parcel_sqft", "bldgimprval",
            "landvalue", "land_use_type_id",
        ])
        _rawb = orca.get_table("buildings").to_frame(
            ["parcel_id", "year_built", "residential_units"]
        )
        _z = orca.get_table("zones").to_frame([
            "percent_vacant_residential_units", "jobs_within_30_min", "transit_jobs_30min",
        ])
        _p = build_parcel_selection_features(
            _rawp, _rawb, _z, year
        )
        _lut_models = _coefs["residential"]
        custom_sel_func = make_res_selection_func(
            _lut_models, _p, recent_demo_boost, demo_rebuild_max_share
        )
        n_lut = len([k for k in _lut_models if k != "fallback"])
        print(f"  Using estimated site-selection model (fallback + {n_lut} per-LUT models)")
    else:
        print("  No site-selection coefs found — using profit-rank fallback")

    debug_res_developer = debug_res_developer.to_frame()

    # LA rates for step 2 alignment
    pcl_la = orca.get_table("parcels").to_frame(["city_id", "large_area_id"])
    city_to_la = pcl_la.groupby("city_id")["large_area_id"].first()
    orig_buildings_la = orig_buildings.copy()
    orig_buildings_la["large_area_id"] = orig_buildings_la["city_id"].map(city_to_la)
    # rolling rate excludes current year (events/refiner are not yet "history")
    la_sim_rate = (
        orig_buildings_la[orig_buildings_la.year_built.between(lookback_year, year - 1)]
        .groupby("large_area_id")["residential_units"].sum() / 7.0
    )
    # historical baseline — floor for LA cap so it can't self-deflate to zero
    la_hist_rate = (
        orig_buildings_la[orig_buildings_la.year_built.between(base_year - 6, base_year)]
        .groupby("large_area_id")["residential_units"].sum() / 7.0
    )
    # units already added this year by events/refiner before developer runs
    la_events = (
        orig_buildings_la[orig_buildings_la.year_built == year]
        .groupby("large_area_id")["residential_units"].sum()
    )

    # City households: pre-transition placed counts plus each LA's change since,
    # so unplaced (transition-added, displaced, moving) households still count.
    # Standalone runs without households_transition fall back to placed counts now.
    snap = (orca.get_injectable("hh_by_city_pre_transition")
            if orca.is_injectable("hh_by_city_pre_transition") else None)
    if snap is not None and snap[0] == year:
        city_hh_snapshot = snap[1]
    else:
        hh_city = households.city_id
        city_hh_snapshot = hh_city[hh_city.notna()].astype(int).value_counts()
    city_trend = city_excess_momentum(year, city_hh_snapshot, city_to_la, city_momentum_fade)
    city_base_hh_share = city_base_share(city_hh_snapshot, city_to_la)
    city_hh = city_households_for_developer(
        households.large_area_id, city_to_la, city_hh_snapshot, city_trend,
        city_base_hh_share, city_demand_band
    )
    share_cap = city_share_cap(
        orig_buildings.groupby("city_id")["supply_units"].sum(), city_to_la, city_share_band
    )
    print("  City households: {:,} placed (snapshot), momentum |{:,.0f}|, LA change {:+,.0f}".format(
        int(city_hh_snapshot.sum()), city_trend.abs().sum(), city_hh.sum() - city_hh_snapshot.sum()))
    if city_demand_band:
        raw = city_households_for_developer(
            households.large_area_id, city_to_la, city_hh_snapshot, city_trend,
            city_base_hh_share
        )
        moved = (city_hh - raw).abs()
        print("  City demand band {:.2f}: {} of {} cities clipped, {:,.0f} households moved".format(
            city_demand_band, int((moved > 0.5).sum()), len(moved), moved.sum() / 2.0))

    # developer inputs, also used for the feasible capacity: a new land phase keeps the
    # parcel's units, so its net units are its units
    dev_parcel_size = parcels.dev_parcel_size
    dev_current_units = parcels.total_units.where(~parcels.land_phased, 0)
    _loss_cap = _res_cfg.get("feasible_loss_capacity", {}) or {}
    _min_apt = int(_res_cfg.get("min_apartment_units", 0) or 0)
    _min_loss_condo = int(_res_cfg.get("min_loss_condo_units", 0) or 0)

    # vacancy floor: housing demolished since the base year is not rebuilt, and the
    # target never goes below the floor (vacancy_floor.py)
    _vf = _load_demolition_cfg().get("vacancy_floor", {}) or {}
    if _vf.get("enabled", False):
        _base_vac = target_res_vacancies_mcd.to_frame()[str(orca.get_injectable("base_year"))]
        _res_floor = pd.Series(vacancy_floor.floor_rate(
            _base_vac, _vf.get("res_share_of_base", _vf["share_of_base"]), _vf["res_min"]), index=_base_vac.index)
        _demo_units = (vacancy_floor.demolished_units(orca.get_table("dropped_buildings").to_frame(
            ["step", "city_id", "residential_units"])) if orca.is_table("dropped_buildings")
            else pd.Series(dtype=float))

    # compute per-city target_units
    city_data = {}
    for cityid, _ in parcels.city_id.to_frame().groupby("city_id"):
        cityid = int(cityid)

        city_orig_buildings = orig_buildings[orig_buildings.city_id == cityid]

        if cityid not in target_vacancies.index:
            continue
        target_vacancy = float(target_vacancies[cityid])

        cur_agents = int(round(city_hh.get(cityid, 0)))
        num_units  = int(city_orig_buildings.supply_units.sum())
        assert target_vacancy < 1.0

        if _vf.get("enabled", False):
            vacancy_gap_signed = float(vacancy_floor.target_space(
                cur_agents, target_vacancy, _demo_units.get(cityid, 0),
                _res_floor.get(cityid, _vf["res_min"]))) - num_units
        else:
            vacancy_gap_signed = cur_agents / (1.0 - target_vacancy) - num_units
        target_units_raw = vacancy_gap_signed

        feas_df   = orca.get_table("feasibility_city_" + str(cityid)).to_frame()
        res_feas  = feas_df[feas_df["form"].isin(res_forms)]
        # units buildable from profitable proposals, the largest per parcel (the table
        # holds several FAR variants and forms per parcel), with Developer.pick's filters
        # and the land phase rules
        net = res_capacity.net_units(res_feas, parcels.ave_unit_size, dev_current_units,
                                     _res_cfg["min_unit_size"])
        allowed = _land_phase_ok(res_feas, net, dev_parcel_size)
        # feasible_loss_capacity: also count the loss-making proposals the least-loss
        # pass can build (its apartment and condo minimums), except in the large areas
        # listed (Detroit: the profitable-only cap limits its loss-making building)
        include_loss = (bool(_loss_cap.get("enabled", False))
                        and city_to_la.get(cityid) not in _loss_cap.get("exclude_large_areas", []))
        if include_loss:
            loss = res_feas["max_profit"].values <= 0
            form = res_feas["form"].values
            allowed &= ~(loss & (((form == "apartment") & (net < _min_apt))
                                 | ((form == "condo") & (net < _min_loss_condo))))
        feasible_units = res_capacity.feasible_capacity(
            res_feas, dev_parcel_size, parcels.ave_unit_size, dev_current_units,
            _res_cfg["min_unit_size"], _res_cfg["max_parcel_size"],
            allowed=allowed, profitable_only=not include_loss)
        target_units = int(np.clip(target_units_raw, 0, feasible_units))
        cap = share_cap.get(cityid, np.nan) if share_cap is not None else np.nan
        headroom = None if pd.isna(cap) else int(max(0, cap - num_units))
        if headroom is not None:
            target_units = min(target_units, headroom)

        city_data[cityid] = {
            "target_units": target_units, "feasible_units": feasible_units,
            "cur_agents": cur_agents,
            "num_units": num_units, "vacancy_gap": int(vacancy_gap_signed),
            "trend": float(city_trend.get(cityid, 0.0)),
            "target_raw": target_units_raw, "la_scale": 1.0,
            "share_headroom": headroom,
        }

    # LA alignment — hard ceiling
    for la_id, la_city_ids in city_to_la.groupby(city_to_la).groups.items():
        active = [m for m in la_city_ids if m in city_data]
        if not active:
            continue
        la_sum    = sum(city_data[m]["target_units"] for m in active)
        # floor la_rate at hist_floor_factor × historical baseline (Fix 2: prevents cap collapse)
        la_rate   = max(float(la_sim_rate.get(la_id, 0)),
                        float(la_hist_rate.get(la_id, 0)) * hist_floor_factor)
        if la_id in la_fixed_rate_las:
            # fixed ceiling: the base-period rate itself (ratio 1), not the rolling rate
            # (which the ceiling itself would raise when construction keeps reaching it)
            la_rate = float(la_hist_rate.get(la_id, 0))
        la_ratio  = 1.0 if la_id in la_fixed_rate_las else la_max_ratio
        # subtract units already built by events/refiner this year (Fix 1: no double-count)
        la_ev     = float(la_events.get(la_id, 0))
        la_allowed = max(0, la_rate * la_ratio - la_ev)
        if la_sum <= 0:
            continue
        if _net_cap_cfg.get("enabled", False):
            # surplus units in one city of the LA offset the gaps of its other cities
            # (events are already in num_units, so not subtracted again)
            la_net_cap = res_capacity.net_gap_cap(
                [city_data[m]["vacancy_gap"] for m in active],
                [city_data[m]["target_units"] for m in active],
                float(_net_cap_cfg.get("mismatch_share", 0.5)))
            print("  LA {}: net gap={:,} positive targets={:,} → net-gap cap={:,.0f} (rate cap={:,.0f})".format(
                la_id, sum(city_data[m]["vacancy_gap"] for m in active), la_sum,
                la_net_cap, la_allowed))
            la_allowed = min(la_allowed, la_net_cap)
        if la_allowed <= 0:
            # events already met or exceeded LA cap — zero out all dev targets
            for m in active:
                city_data[m]["target_units"] = 0
                city_data[m]["la_scale"] = 0.0
            print("  LA {}: events={:.0f} ≥ cap={:.0f} → dev=0 (all city targets zeroed)".format(
                la_id, la_ev, la_rate * la_ratio))
            continue
        scale = float(min(la_allowed / la_sum, la_max_scale))
        if abs(scale - 1.0) < 1e-4:
            continue
        print("  LA {}: raw_sum={:,} la_rate={:.0f} la_ev={:.0f} → scale={:.3f}".format(
            la_id, la_sum, la_rate, la_ev, scale))
        for m in active:
            d = city_data[m]
            d["target_units"] = int(np.clip(d["target_units"] * scale, 0, d["feasible_units"]))
            d["la_scale"] = round(scale, 4)

    # Type mix: split each large area's developer units by the target form shares
    # (after this year's events), then over its cities by their targets. The band_*
    # columns of the mix table are not used yet
    mix_cfg = type_mix.type_mix_cfg(_res_cfg)
    form_targets = {}
    quota_rows, city_quota_rows, proposals, funnel_rows = [], [], [], []
    # an apartment needs at least this many net units (a multi-family building); also
    # the smallest city apartment quota (type mix)
    min_apt = int(_res_cfg.get("min_apartment_units", 0) or 0)
    min_units_by_form = {"apartment": min_apt} if min_apt else None
    # a loss-making condo needs at least this many net units (least-loss pass only; the
    # profitable passes and the city condo quotas do not change)
    min_loss_condo = int(_res_cfg.get("min_loss_condo_units", 0) or 0)
    if mix_cfg:
        shares = type_mix.load_shares(
            os.path.join(misc.configs_dir(), mix_cfg["file"]), year, mix_cfg["scenario"])
        ev_units = (orig_buildings_la[orig_buildings_la.year_built == year]
                    .groupby(["large_area_id", "building_type_id"])["residential_units"].sum())
        for la_id, la_city_ids in city_to_la.groupby(city_to_la).groups.items():
            active = {m: city_data[m]["target_units"] for m in la_city_ids if m in city_data}
            if not active or la_id not in shares.index:
                continue
            ev_f = {f: float(ev_units.get((la_id, b), 0)) for f, b in type_mix.FORM_BTYPE.items()}
            quota = type_mix.developer_quota(sum(active.values()), ev_f, shares.loc[la_id].to_dict())
            print("  LA {} type mix: developer {:,} = {} | events {}".format(
                la_id, sum(active.values()), quota, {f: int(v) for f, v in ev_f.items()}))
            quota_rows += [{"year": year, "large_area_id": la_id, "form": f,
                            "share": shares.loc[la_id].to_dict().get(f), "event_units": ev_f[f],
                            "developer_total": sum(active.values()), "developer_quota": quota[f]}
                           for f in quota]
            for f, q in quota.items():
                requested = type_mix.allocate_to_cities(q, active)
                n_min = min_apt if f == "apartment" else 0
                for m, u in type_mix.allocate_to_cities(q, active, min_units=n_min).items():
                    form_targets[(m, f)] = u
                    city_quota_rows.append({"year": year, "large_area_id": la_id, "city_id": m,
                                            "form": f, "requested": requested[m], "quota": u})

    # snapshot units before developer loop to isolate developer additions from refiner
    _units_before = orca.get_table("buildings").to_frame(["year_built", "residential_units"])
    _units_before = int(_units_before[_units_before["year_built"] == year]["residential_units"].sum())

    # start building
    for cityid, d in city_data.items():
        target_units  = d["target_units"]
        feasible_units = d["feasible_units"]

        print(
            "developing residential for city {} | "
            "agents={:,} units={:,} vac_gap={:+,} | "
            "trend={:+.0f} raw={:.0f} | "
            "feasible={:,} share_room={} la_scale={:.3f} target={:,}\n".format(
                cityid,
                d["cur_agents"], d["num_units"], d["vacancy_gap"],
                d["trend"], d["target_raw"],
                feasible_units,
                "-" if d["share_headroom"] is None else "{:,}".format(d["share_headroom"]),
                d["la_scale"], target_units,
            )
        )

        def _develop(units, forms, profit, built=None, pool=None, size_limit=False):
            n = len(proposals)
            out = run_developer(
                units,
                "city_%d" % cityid,
                forms,
                orca.get_table("buildings"),
                "residential_units",
                dev_parcel_size,
                parcels.ave_unit_size,
                dev_current_units,
                "res_developer.yaml",
                add_more_columns_callback=add_phased_res_columns,
                custom_selection_func=custom_sel_func,
                profit=profit,
                exclude_parcels=built,
                record=proposals,
                min_units_by_form=(dict(min_units_by_form or {}, condo=min_loss_condo)
                                   if profit == "unprofitable" and min_loss_condo
                                   else min_units_by_form),
                funnel=funnel_rows,
                size_limit=size_limit,
            )
            for p in proposals[n:]:
                p["year"], p["city_id"], p["pool"] = year, cityid, pool or profit
            if funnel_rows and "year" not in funnel_rows[-1]:
                # the target (and size limit) of a remainder call is the city's remaining
                # units, not a form quota
                funnel_rows[-1].update(year=year, city_id=cityid, forms="|".join(forms),
                                       pool=pool or profit, selected_units=out[0],
                                       target_basis="city_remaining" if pool == "remainder"
                                       else "form_quota")
            return out

        by_form, below_breakeven = {}, 0
        if not mix_cfg:
            # profitable proposals only, also with only_built: false (type mix needs that
            # setting; without the mix, loss-making proposals must not be built)
            units_added, parcels_idx_to_update = _develop(target_units, res_forms, "profitable")
        else:
            # each form builds its target from profitable proposals first, then from
            # the least-loss proposals; the site-selection model picks within each
            # pool. A remainder left by forms without proposals uses the profitable
            # proposals of all forms, as without the rule. In every pass, no proposal is
            # larger than the remaining target of the pass (+ the overshoot tolerance)
            built, parcels_idx_to_update = set(), []
            for f in res_forms:
                tf, got = form_targets.get((cityid, f), 0), 0
                for profit in ("profitable", "unprofitable"):
                    if tf - got <= 0:
                        break
                    u, pids = _develop(tf - got, [f], profit, built, size_limit=True)
                    got += u
                    parcels_idx_to_update += pids
                    if profit == "unprofitable":
                        below_breakeven += u
                by_form[f] = got
            rest = target_units - sum(by_form.values())
            if rest > 0:
                u, pids = _develop(rest, res_forms, "profitable", built, pool="remainder",
                                   size_limit=True)
                by_form["remainder"] = u
                parcels_idx_to_update += pids
            units_added = sum(by_form.values())

        _calculate_pct_undev(parcels, parcels_idx_to_update, year)

        debug_res_developer = pd.concat(
            [debug_res_developer, pd.DataFrame([{
                "year":          year,
                "city_id":       cityid,
                "cur_agents":    d["cur_agents"],
                "num_units":     d["num_units"],
                "vacancy_gap":   d["vacancy_gap"],
                "trend":         round(d["trend"], 1),
                "target_raw":    round(d["target_raw"], 1),
                "la_scale":      d["la_scale"],
                "share_headroom": d["share_headroom"],
                "feasible_units": feasible_units,
                "target_units":  target_units,
                "units_added":   units_added,
                **({"units_" + f: by_form.get(f, 0) for f in list(res_forms) + ["remainder"]}
                   if mix_cfg else {}),
                **({"units_below_breakeven": below_breakeven} if mix_cfg else {}),
            }])],
            ignore_index=True,
        )
        if units_added < target_units:
            print(
                " ***  Not enough housing units built for city %s, target: %s, built: %s"
                % (cityid, target_units, int(units_added))
            )

    # ── annual log ────────────────────────────────────────────────────────────
    nb = orca.get_table("buildings").to_frame(["year_built", "residential_units", "building_type_id", "parcel_id"])
    nb = nb[nb["year_built"] == year].copy()
    nb["large_area_id"] = nb["parcel_id"].map(pcl_la["large_area_id"])

    # reg_7yr = rolling 7yr average of all prior-year builds (developer + events)
    reg_7yr  = orig_buildings[
        (orig_buildings.year_built >= lookback_year) & (orig_buildings.year_built < year)
    ].residential_units.sum() / 7.0
    la_total = nb.groupby("large_area_id")["residential_units"].sum()
    # la_events already computed above (units added by events/refiner before developer ran)
    la_dev   = (la_total.subtract(la_events, fill_value=0)).clip(lower=0)
    reg_dev  = int(la_dev.sum())
    run_name = os.path.basename(orca.get_injectable("data_out_dir")) if orca.is_injectable("data_out_dir") else "test"
    utils.log_res_developer_year(year, reg_7yr, reg_dev, la_hist_rate, la_dev, la_events, nb, run_name)

    # log the target and result in this year's run
    orca.add_table("debug_res_developer", debug_res_developer)
    if orca.is_injectable("data_out_dir"):
        city_rows = debug_res_developer[debug_res_developer["year"] == year].copy()
        city_rows["large_area_id"] = city_rows["city_id"].map(city_to_la)
        _append_res_diagnostics(orca.get_injectable("data_out_dir"), {
            "res_developer_city": city_rows,
            "res_type_quota_la": pd.DataFrame(quota_rows),
            "res_selected_proposals": pd.concat(proposals) if proposals else pd.DataFrame(),
            "res_type_quota_city": pd.DataFrame(city_quota_rows),
            "res_pool_funnel": pd.DataFrame(funnel_rows),
        })

    sync_parcel_improvement_values()


def _nonres_group_passes(develop, target_units, feas_name, least_loss):
    """Developer passes for one city x business form group.

    develop(target, record, **kw): run_developer for the group. The profit pass (no profit
    argument) leaves only the profitable proposals in the city table feas_name. With
    least_loss, the full table minus the parcels built in this group goes back to orca after
    the profit pass, also when that pass filled the target, so the later groups of the city
    keep their loss-making proposals. The least-loss pass then builds the rest of the target
    from the proposals with the least loss per sqft.
    Returns (spaces added, parcels to update, profit picks, least-loss picks,
    least-loss spaces or None when the least-loss pass did not run).
    """
    full_city = orca.get_table(feas_name).to_frame() if least_loss else None
    rec, rec_ll, added_ll, pids_ll = [], [], None, []
    spaces_added, pids = develop(target_units, rec)
    if least_loss:
        built = pd.concat(rec).parcel_id if rec else []
        orca.add_table(feas_name, full_city[~full_city.index.isin(built)])
        rest = target_units - int(spaces_added)
        if rest > 0:
            added_ll, pids_ll = develop(
                rest, rec_ll, profit="unprofitable",
                # equal chance in the least-loss pool (the default weights need profit > 0)
                profit_to_prob_func=lambda d: pd.Series(1.0 / len(d), index=d.index))
            if rec_ll:
                # run_developer keeps built parcels in the table when profit is set: drop them
                ft = orca.get_table(feas_name).to_frame()
                orca.add_table(feas_name, ft[~ft.index.isin(pd.concat(rec_ll).parcel_id)])
    total = spaces_added + (added_ll or 0)
    return total, list(pids) + list(pids_ll), rec, rec_ll, added_ll


@orca.step()
def non_residential_developer(jobs, parcels, target_nonres_vacancies_mcd,
                              btype_form_map, building_sqft_per_job):
    """
    Non-residential space developer step, by city and building form.

    Targets come from target_nonres_vacancies_mcd, a (cityid, form) x year table
    whose `form` axis is the btype_form_map group (retail, office, industrial,
    medical, entertainment, hospitality, other), not a proforma form.

    Vacancy is measured on that same grouping, because target_vacancies/nonres_target_vacancies.py
    anchors each rate on the group's aggregate base-year vacancy
    (sum(jobs) / sum(job_spaces) over every btype in the group). One target is
    derived per city x group and the group's proforma forms are handed to the
    developer together, which then picks among them on profit.

    `other` covers the building types outside btype_form_map (educational,
    religious, governmental, TCU, agricultural, parking...). The proforma has no
    form for them, so they carry a target that cannot be built; they are skipped
    and counted.

    Parameters:
    jobs (orca.DataFrameWrapper): Jobs
    parcels (orca.DataFrameWrapper): Parcels
    target_nonres_vacancies_mcd (orca.DataFrameWrapper): (cityid, form) x year
        target vacancy rates.

    Returns:
    None
    """
    year = orca.get_injectable("year")
    year_col = str(year)
    tgt = target_nonres_vacancies_mcd.to_frame()
    if year_col not in tgt.columns:
        raise RuntimeError(
            "target_nonres_vacancies_mcd has no column %r (has %s..%s)"
            % (year_col, tgt.columns[1], tgt.columns[-1])
        )

    # The target GROUP aggregate vacancy
    groups = {
        grp: v for grp, v in btype_form_map.items() if grp != "residential"
    }
    sqft_per_job = building_sqft_per_job.to_frame()["building_sqft_per_job"]

    # get original buildings table
    orig_buildings = orca.get_table("buildings").to_frame(
        ["job_spaces", "city_id", "building_type_id", "non_residential_sqft"]
    )

    orig_jobs = jobs.to_frame(['building_id', 'home_based_status', 'city_id'])
    orig_jobs = orig_jobs[orig_jobs.home_based_status == 0]

    # vacancy floor: job spaces demolished since the base year are not rebuilt, and the
    # target never goes below the floor (vacancy_floor.py)
    vf = _load_demolition_cfg().get("vacancy_floor", {}) or {}
    if vf.get("enabled", False):
        base_tgt = tgt[str(orca.get_injectable("base_year"))].astype(float)
        nonres_floor = pd.Series(vacancy_floor.floor_rate(base_tgt, vf["share_of_base"]),
                                 index=base_tgt.index)
        btype_group = {bt: grp for grp, gdef in groups.items() for bt in gdef["btypes"]}
        # rebuild share (default 0): part of the scored business demolition the developer
        # may build again (reviews/nonres_small_mcd_1203/ab_screen.py, 2026-12-03)
        rebuild_share = float(vf.get("nonres_rebuild_share", 0.0) or 0.0)
        print("  [nonres] rebuild share of scored demolition %.2f" % rebuild_share)
        demo_spaces = (vacancy_floor.demolished_job_spaces(
            orca.get_table("dropped_buildings").to_frame(
                ["step", "city_id", "building_type_id", "non_residential_sqft"]),
            sqft_per_job, btype_group, rebuild_share) if orca.is_table("dropped_buildings")
            else pd.Series(dtype=float))

    # least-loss pass: the space the profitable proposals leave unbuilt comes from the
    # least-loss proposals (the amount follows the vacancy target, profit picks the sites)
    with open(os.path.join(misc.configs_dir(), "nonres_developer.yaml")) as f:
        least_loss = bool((yaml.load(f, Loader=yaml.FullLoader).get("least_loss") or {})
                          .get("enabled", False))
    shifters_on = orca.get_injectable("cost_shifters")["calibration"].get("apply_non_residential", True)
    print("  [nonres] least-loss pass %s; business cost shifters %s"
          % ("on" if least_loss else "off", "on" if shifters_on else "off"))
    least_loss_total = 0

    skipped_no_target = 0
    skipped_no_stock = 0
    diag = []  # one row per city x group, written to diagnostics/nonres_developer_city.csv
    picked = []  # selected proposals, written to diagnostics/nonres_selected_proposals.csv

    # loop through cities
    for cityid, _ in parcels.city_id.to_frame().groupby("city_id"):
        cityid = int(cityid)
        city_buildings = orig_buildings[orig_buildings.city_id == cityid]
        city_jobs = orig_jobs[orig_jobs.city_id == cityid]

        # loop through building-form groups, the grouping the targets are built on
        for group, gdef in groups.items():
            row = {"year": year, "city_id": cityid, "form": group}
            diag.append(row)
            if (cityid, group) not in tgt.index:
                skipped_no_target += 1
                row["skip"] = "no_target"
                continue
            target_vacancy = float(tgt.loc[(cityid, group), year_col])
            if not (0.0 <= target_vacancy < 1.0):
                raise RuntimeError(
                    "target_nonres_vacancies_mcd[(%s,%s)][%s] = %r is outside [0,1)"
                    % (cityid, group, year_col, target_vacancy)
                )

            # every btype in the group, so the denominator matches the target
            grp_blds = city_buildings[
                city_buildings.building_type_id.isin(gdef["btypes"])
            ]
            num_units = grp_blds.job_spaces.sum()
            row["target_vacancy"] = target_vacancy
            if num_units <= 0:
                # no existing stock of this group here: no vacancy to measure
                skipped_no_stock += 1
                row["skip"] = "no_stock"
                continue
            num_agents = city_jobs.building_id.isin(grp_blds.index).sum()

            if vf.get("enabled", False):
                demolished = float(demo_spaces.get((cityid, group), 0))
                target_spaces = float(vacancy_floor.target_space(
                    num_agents, target_vacancy, demolished,
                    nonres_floor.get((cityid, group), 0.0)))
            else:
                demolished, target_spaces = 0.0, num_agents / (1 - target_vacancy)
            target_units = int(max(target_spaces - num_units, 0))
            row.update(jobs=int(num_agents), spaces=int(num_units),
                       vacancy=1 - num_agents / float(num_units),
                       demolished_spaces=demolished, target_spaces=target_spaces,
                       requested=target_units)
            if target_units <= 0:
                row["skip"] = "no_gap"
                continue

            print(f"Developing {group} spaces for city {cityid}:")
            print("Number of agents: {:,}".format(num_agents))
            print("Number of agent spaces: {:,}".format(int(num_units)))
            print("Current vacancy = {:.2f}".format(1 - num_agents / float(num_units)))
            print(
                "Target vacancy = {:.2f}, target of new units = {:,}".format(
                    target_vacancy, target_units
                )
            )

            # Group sqft per job rate 
            gs = grp_blds.groupby("building_type_id")["non_residential_sqft"].sum()
            rates = sqft_per_job.reindex(gs.index)
            ok = rates.notna() & (rates > 0) & (gs > 0)
            group_sqft_per_job = (
                float(gs[ok].sum() / (gs[ok] / rates[ok]).sum())
                if ok.any() and (gs[ok] / rates[ok]).sum() > 0 else None
            )

            # run nonres developer step: profit pass, then (least_loss) the least-loss pass
            def develop(target, record, **kw):
                return run_developer(
                    target,
                    "city_%d" % cityid,
                    gdef["forms"],
                    orca.get_table("buildings"),
                    "job_spaces",
                    parcels.parcel_size,
                    parcels.ave_unit_size,
                    parcels.total_job_spaces,
                    "nonres_developer.yaml",
                    add_more_columns_callback=add_extra_columns_nonres,
                    bldg_sqft_per_job=group_sqft_per_job,
                    record=record,
                    **kw,
                )

            spaces_added, parcels_idx_to_update, rec, rec_ll, added_ll = _nonres_group_passes(
                develop, target_units, "feasibility_city_%d" % cityid, least_loss)
            picked += [r.assign(year=year, city_id=cityid, group=group) for r in rec]
            picked += [r.assign(year=year, city_id=cityid, group=group, pool="least_loss")
                       for r in rec_ll]
            if added_ll is not None:
                row["built_least_loss"] = int(added_ll)
                least_loss_total += int(added_ll)

            _calculate_pct_undev(parcels, parcels_idx_to_update, year)
            row["built"] = int(spaces_added)
            row["skip"] = "" if spaces_added > 0 else "no_feasible"

    if orca.is_injectable("data_out_dir"):
        _append_res_diagnostics(orca.get_injectable("data_out_dir"),
                                {"nonres_developer_city": pd.DataFrame(diag, columns=[
                                    "year", "city_id", "form", "skip", "target_vacancy", "jobs",
                                    "spaces", "vacancy", "demolished_spaces", "target_spaces",
                                    "requested", "built", "built_least_loss"]),
                                 "nonres_selected_proposals": pd.concat(picked) if picked else pd.DataFrame()})
    if skipped_no_target:
        print("  [nonres] %d city x group combinations had no target "
              "(the 'other' group has no proforma form and is not buildable)"
              % skipped_no_target)
    if skipped_no_stock:
        print("  [nonres] %d city x group combinations skipped: no existing job spaces"
              % skipped_no_stock)
    if least_loss:
        print("  [nonres] %d: least-loss pass built %d job spaces" % (year, least_loss_total))

    sync_parcel_improvement_values()


@orca.step()
def update_sp_filter(buildings):
    """
    Update the 'sp_filter' column of the 'buildings' table for selected building types.

    This step updates the 'sp_filter' column of the 'buildings' table based on the specified
    'building_type_id' values. It sets the 'sp_filter' value to -1 for buildings with building
    types that match the selected building type IDs. This step is used to exclude building from
    demolition and LCM processes 

    Parameters:
    buildings (orca.DataFrameWrapper): Buildings data table.

    Returns:
    None
    """
    # update sp_filter to -1 for selected building_types
    selected_btypes = assumptions.PROTECTED_BTYPES

    updated_buildings = buildings.to_frame(buildings.local_columns)
    print(
        "Updating %s buildings sp_filter to -1"
        % (
            updated_buildings.loc[
                updated_buildings.building_type_id.isin(selected_btypes)
            ].shape[0]
        )
    )

    # set sp_filter to -1
    updated_buildings.loc[
        updated_buildings.building_type_id.isin(selected_btypes), "sp_filter"
    ] = -1

    # update buildings table
    orca.add_table("buildings", updated_buildings)


@orca.step()
def build_networks(parcels):
    import yaml

    # networks in semcog_networks.h5
    with open(
        "configs/available_networks_2050.yaml", "r"
    ) as stream:
        dic_net = yaml.load(stream, Loader=yaml.FullLoader)

    year = orca.get_injectable("year")
    utils.run_log(f"\tyear: {year} | {time.ctime()}")


    # The 2030 highway network is retired. All years use the 2025 network bundle.
    lstnet = [
        {
            "name": "osm_walk_2024",
            "cost": "cost1",
            "prev": 16400,
            "net": "net_walk",
            "nodeid_col": "nodeid_walk",
        },
        {
            "name": "highway_ext_2025",
            "cost": "cost1",
            "prev": 60,  # 60 minutes
            "net": "net_drv",
        },
        {
            # Snap parcels to non-highway nodes, then use those shared node IDs
            # for full-drive network aggregation.
            "name": "highway_ext_2025",
            "cost": "cost1",
            "net": "net_drv_local",
            "nodes_key": "local_nodes",
            "edges_key": "local_edges",
            "nodeid_col": "nodeid_drv",
        },
    ]

    # All years use the same network bundle (see lstnet above), so retain each
    # network's cache and rebuild only a network that is missing.
    missing_networks = [
        n for n in lstnet if not orca.is_injectable(n["net"])
    ]
    if missing_networks:
        st = pd.HDFStore(input_paths.NETWORKS_2050_H5, "r")
        pdna.network.reserve_num_graphs(2)

        for n in missing_networks:
            n_dic_net = dic_net[n["name"]]
            nodes_key = n.get("nodes_key", "nodes")
            edges_key = n.get("edges_key", "edges")
            nodes, edges = st[n_dic_net[nodes_key]], st[n_dic_net[edges_key]]
            net = pdna.Network(
                nodes["x"],
                nodes["y"],
                edges["from"],
                edges["to"],
                edges[[n_dic_net[n["cost"]]]],
            )
            if "prev" in n:
                net.precompute(n["prev"])
                net.init_pois(num_categories=10, max_dist=n["prev"], max_pois=5)

            orca.add_injectable(n["net"], net)

        # Reassign parcel node IDs only for networks recreated above.
        p = parcels.local
        for n in missing_networks:
            if "nodeid_col" in n:
                p[n["nodeid_col"]] = orca.get_injectable(n["net"]).get_node_ids(
                    p["centroid_x"], p["centroid_y"]
                )
        orca.add_table("parcels", p)


@orca.step()
def neighborhood_vars(jobs, households, buildings):
    b = buildings.to_frame(["large_area_id"])
    j = jobs.to_frame(jobs.local_columns)
    h = households.to_frame(households.local_columns)

    ## jobs
    idx_invalid_building_id = np.isin(j.building_id, b.index.values) == False
    if idx_invalid_building_id.sum() > 0:
        print(
            (
                "we have jobs with bad building id's there are #",
                idx_invalid_building_id.sum(),
            )
        )
        j.loc[idx_invalid_building_id, "building_id"] = np.random.choice(
            b.index.values, idx_invalid_building_id.sum()
        )
        # TODO: keep LA the same
        j["large_area_id"] = misc.reindex(b.large_area_id, j.building_id)
        orca.add_table("jobs", j)

    ## households
    idx_invalid_building_id = np.isin(h.building_id, b.index.values) == False
    if idx_invalid_building_id.sum() > 0:
        print(
            (
                "we have households with bad building id's there are #",
                idx_invalid_building_id.sum(),
            )
        )
        h.loc[idx_invalid_building_id, "building_id"] = np.random.choice(
            b.index.values, idx_invalid_building_id.sum()
        )
        # TODO: keep LA the same
        h["large_area_id"] = misc.reindex(b.large_area_id, h.building_id)
        orca.add_table("households", h)

    building_vars = set(orca.get_table("buildings").columns)

    nodes = networks.from_yaml(orca.get_injectable("net_walk"), "networks_walk.yaml")
    # print nodes.describe()
    # print pd.Series(nodes.index).describe()
    orca.add_table("nodes_walk", nodes)
    # Disaggregate nodal variables to building.
    for var in orca.get_table("nodes_walk").columns:
        if var not in building_vars:
            variables.make_disagg_var("nodes_walk", "buildings", var, "nodeid_walk")

    nodes = networks.from_yaml(orca.get_injectable("net_drv"), "networks_drv.yaml")
    # print nodes.describe()
    # print pd.Series(nodes.index).describe()
    orca.add_table("nodes_drv", nodes)
    # Disaggregate nodal variables to building.
    for var in orca.get_table("nodes_drv").columns:
        if var not in building_vars:
            variables.make_disagg_var("nodes_drv", "buildings", var, "nodeid_drv")



@orca.step()
def refine_housing_units(households, buildings, mcd_total):
    """ Refine housing units before mcd_hu_sampling to allow it matching mcd_total or 
    total unplaced households depends on which one is larger

    Args:
        households (DataFrame Wrapper): households
        buildings (DataFrame Wrapper): buildings
        mcd_total (DataFrame Wrapper): mcd_total
    """
    year = orca.get_injectable("year")
    b = buildings.to_frame(
        buildings.local_columns + [
            "hu_filter", "sp_filter", "semmcd", 
            "large_area_id", "vacant_residential_units"
        ]
    )
    mcd_total = mcd_total.to_frame([str(year)])

    # get units
    bunits = b["residential_units"]
    bunits = bunits[bunits.index.values >= 0]
    bunits = bunits[bunits > 0]
    # generate housing units from units
    indexes = np.repeat(bunits.index.values, bunits.values.astype("int"))
    housing_units = b.loc[indexes]
    # filter out unplaceable HU
    housing_units = housing_units[housing_units["hu_filter"] == 0]
    housing_units = housing_units[housing_units["sp_filter"] >= 0]
    hu_by_mcd = b.groupby(['semmcd']).sum().residential_units.astype(int) 

    mcd_target = mcd_total[str(year)]

    hu_mcd_diff = pd.DataFrame([], index=hu_by_mcd.index.union(mcd_target.index))
    hu_mcd_diff.index.name = "semmcd"
    hu_mcd_diff["hu"] = hu_by_mcd
    hu_mcd_diff["target"] = mcd_target
    hu_mcd_diff = hu_mcd_diff.fillna(0)
    hu_mcd_diff["diff"] = (hu_mcd_diff["target"] - hu_mcd_diff["hu"]).astype(int)
    hu_mcd_diff_gt_0 = hu_mcd_diff[hu_mcd_diff["diff"] > 0]

    for city, row in hu_mcd_diff_gt_0.iterrows():
        add_hu = int(row["diff"] * 1.2)
        local_units = housing_units.loc[
            (housing_units.building_type_id.isin([81, 82, 83]))
            & (housing_units.city_id == city)
        ]
        # filter out hu_filter and sp_filter
        local_units = local_units[local_units["hu_filter"] == 0]
        local_units = local_units[local_units["sp_filter"] >= 0]
        new_units = local_units.sample(
            add_hu, replace=False, random_state=1
        ).index.value_counts()
        b.loc[new_units.index, "residential_units"] += new_units
        print(
            "Adding %s units to city %s, actually added %s"
            % (add_hu, city, new_units.sum())
        )

    # TODO: ensure LA has enough HU for unplaced HH
    la_ids = b.large_area_id.unique()
    h = households.local
    for la_id in la_ids:
        # getting placeable empty housing units
        la_empty_units = b[(b.large_area_id == la_id) & (b.hu_filter == 0) & (
            b.sp_filter >= 0)].vacant_residential_units.sum()
        # getting unplaced households count
        la_unplaced_hh = h[(h.large_area_id == la_id) & (h.building_id == -1)].shape[0]
        print( "%s: la_empty_units %s la_unplaced_hh %s" % (la_id, la_empty_units, la_unplaced_hh))
        if la_empty_units < la_unplaced_hh: 
            # not enough la_empty_units for unplaced hhs
            # sample LA housing units to match
            diff = la_unplaced_hh - la_empty_units
            local_units = housing_units.loc[
                (housing_units.building_type_id.isin([81, 82, 83]))
                & (housing_units.large_area_id == la_id)
            ]
            # filter out hu_filter and sp_filter
            local_units = local_units[local_units["hu_filter"] == 0]
            local_units = local_units[local_units["sp_filter"] >= 0]
            print( "%s missing %s HU: total housing units of %s" % (la_id, diff, local_units.sum()))
            new_units = local_units.sample(
                int(diff), replace=False, random_state=1).index.value_counts()
            b.loc[new_units.index, "residential_units"] += new_units
            print(
                "Adding %s units to large_area %s, actually added %s"
                % (diff, la_id, new_units.sum())
            )

    # update res_units in building table
    buildings.update_col_from_series(
        "residential_units", b["residential_units"], cast=True
    )

def _print_number_unplaced(df, fieldname="building_id"):
    """
    Just an internal function to use to compute and print info on the number
    of unplaced agents.
    """
    counts = (df[fieldname] == -1).sum()
    print("Total currently unplaced: %d" % counts)


def remove_unplaced_agents():
    """
    unplaced jobs and households and jobs are removed 
    """
    for tbl in ["households", "jobs"]:
        df = orca.get_table(tbl).local
        df = df.loc[df.building_id != -1]
        orca.add_table(tbl, df)
