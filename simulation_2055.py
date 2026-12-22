import orca
import shutil
import sys
import os
import pandas as pd
import utils
import input_paths

# inputs on the network share are read from a local copy
input_paths.use_local_cache()

# ===============
## Config
# ===============
# get run number and set up log file
data_out = utils.get_run_filename()
orca.add_injectable("data_out_dir", data_out.replace(".h5", ""))
orca.add_injectable("run_h5", data_out)  # real_estate_adjustment saves its base LA prices here
print(data_out)
# run config
# FINAL_YEAR / RUN_OUTPUT_INDICATORS environment settings allow a short check run
# without editing this file; the defaults are the full run
RUN_OUTPUT_INDICATORS = os.environ.get("RUN_OUTPUT_INDICATORS", "1") == "1"
base_year = 2025
final_year = int(os.environ.get("FINAL_YEAR", "2055"))
indicator_spacing = 5
upload_to_carto = False
run_debug = False
# model paths (all external inputs are centralized in input_paths.py)
orca.add_injectable('hlcm_model_path', input_paths.HLCM_MODEL_DIR)
orca.add_injectable('elcm_model_path', input_paths.ELCM_MODEL_DIR)
orca.add_injectable('xgb_repm_dir', input_paths.REPM_MODEL_DIR)
orca.add_injectable('yaml_configs', 'yaml_configs_elcm_hlcm.yaml')
# base/final years
orca.add_injectable('base_year', base_year)
orca.add_injectable('final_year', final_year)
# scenario controls
orca.add_injectable('ENABLE_SCENARIO', False)
orca.add_injectable('scenario_hh_control_path', input_paths.SCENARIO_HH_CONTROL_CSV)
orca.add_injectable('scenario_remi_total_pop', input_paths.SCENARIO_REMI_POP_CSV)
orca.add_injectable('scenario_emp_control_path', input_paths.SCENARIO_EMP_CONTROL_CSV)
# household-pop target: inputs provide remi_hh_pop, so no fallback to the legacy
# total-pop table (households_transition raises if remi_hh_pop is absent)
orca.add_injectable('allow_total_pop_fallback', False)
# households matching no control category: warn (False) or raise (True)
orca.add_injectable('require_full_control_coverage', False)
# city HH + HH pop rebalance after HLCM: target check vs controls + household shifts/swaps
# On only on branch hh-pop-rebalance-1219, for the one-time run that must match the city targets; keep False elsewhere.
HH_POP_REBALANCE = False
orca.add_injectable('hh_pop_rebalance', HH_POP_REBALANCE)
orca.add_injectable('city_hh_targets_path', input_paths.CITY_HH_TARGETS_CSV)
orca.add_injectable('city_hh_pop_targets_path', input_paths.CITY_HH_POP_TARGETS_CSV)
# city job rebalance after ELCM + job scaling: target check vs controls + job shifts
# On only on branch hh-pop-rebalance-1219 (one-time run, as HH_POP_REBALANCE); keep False elsewhere.
JOB_REBALANCE = False
orca.add_injectable('job_rebalance', JOB_REBALANCE)
orca.add_injectable('city_job_targets_path', input_paths.CITY_JOB_TARGETS_CSV)
# Nominal growth on prices and construction costs; issue #130
REMI_PRICE_GROWTH = False
orca.add_injectable('remi_price_growth', REMI_PRICE_GROWTH)
# dollar year of the proforma construction costs (RSMeans data release 2024)
orca.add_injectable('construction_cost_year', 2024)
# run-level random seed; None draws a fresh one (logged in run_config.yaml)
RANDOM_SEED = 271828
if RANDOM_SEED is None:
    import numpy as _np
    RANDOM_SEED = int(_np.random.SeedSequence().entropy & 0xFFFFFFFF)
orca.add_injectable('random_seed', RANDOM_SEED)
print('using random_seed', RANDOM_SEED)
# Checkpoint config: SEMCOG_RESUME=<run h5 name in the runs dir> resumes from its last
# finished year. To stop a run before its next year: touch <run h5 without .h5>.STOP
orca.add_injectable('use_checkpoint', bool(os.environ.get('SEMCOG_RESUME')))
orca.add_injectable('runnum_to_resume', os.environ.get('SEMCOG_RESUME', 'run1365.h5'))
# run_config.yaml and copies of key model configs in run folder
utils.write_run_metadata(
    data_out,
    input_paths.BASE_HDF,
    {
        "RUN_OUTPUT_INDICATORS": RUN_OUTPUT_INDICATORS,
        "indicator_spacing": indicator_spacing,
        "upload_to_carto": upload_to_carto,
        "run_debug": run_debug,
        "REMI_PRICE_GROWTH": REMI_PRICE_GROWTH,
        "HH_POP_REBALANCE": HH_POP_REBALANCE,
        "JOB_REBALANCE": JOB_REBALANCE,
    },
)

# =================
## Initialize Model
# =================
import models

# rebalance targets: read once from the share here, kept in memory for the run (no read later)
for _k, _f, _need in (('city_hh_targets', input_paths.CITY_HH_TARGETS_CSV, HH_POP_REBALANCE),
                      ('city_hh_pop_targets', input_paths.CITY_HH_POP_TARGETS_CSV, HH_POP_REBALANCE),
                      ('city_job_targets', input_paths.CITY_JOB_TARGETS_CSV, JOB_REBALANCE)):
    if _need:
        orca.add_injectable(_k, utils.read_city_targets(
            _f, cities=orca.get_injectable('store')['cities'] if _k == 'city_job_targets' else None))
        print('[city targets] %s: %s' % (_k, _f), flush=True)
from urbansim.utils import misc, networks
import time
import logging
from datetime import datetime

try:
    from zoneinfo import ZoneInfo
    _eastern = ZoneInfo("America/Detroit")
    def _eastern_now():
        return datetime.now(_eastern).strftime("%Y-%m-%d %H:%M:%S %Z")
except ImportError:
    import pytz
    _eastern = pytz.timezone("America/Detroit")
    def _eastern_now():
        return datetime.now(_eastern).strftime("%Y-%m-%d %H:%M:%S %Z")
start_time = time.time()
run_info = f"""data_out: {data_out} \
            \nRun number: {os.path.basename(data_out.replace('.h5', ''))} \
            \nStart time: {_eastern_now()}"""
utils.run_log(run_info)
if run_debug is True:
    utils.debug_log()
run_start = base_year if not orca.get_injectable('use_checkpoint') else orca.get_injectable('checkpoint_year')

# =============
## Simulation
# =============
# run init_taz_hlcm_trend_by_year before main iter
orca.run([
    'init_taz_hlcm_trend_by_year',
])

# main iteration
try:
    orca.run(
        [
            "check_stop_file",  # stop before this year when <run>.STOP exists
            "clear_iteration_cache",  # drop last year's memoized derived cols
            "build_networks",
            "neighborhood_vars",
            "update_taz_hlcm_trend",
            "log_memory",  # after networks + accessibility
            "cache_hh_seeds", # only run on first year
            "scheduled_demolition_events",
            "scored_demolition_events",
            "scheduled_development_events",
            "refiner",
            "deliver_phased_units",  # next phase of unfinished developer projects
            "households_transition",
            "workers_adjustment_model",
            "households_relocation",
            "jobs_transition",
            # "jobs_relocation",
            "log_memory",  # after transition/relocation
            "feasibility",
            "residential_developer",
            "non_residential_developer",
            "update_sp_filter",
            "log_memory",  # after developer
        ]
        + orca.get_injectable("repm_step_names")
        + ["real_estate_adjustment"]
        # + ["refine_housing_units"]
        # + ["mcd_hu_sampling"]
        + ["log_memory"]  # after REPM + housing-unit refine
        + orca.get_injectable("hlcm_step_names")
        + (["hh_pop_rebalance"] if HH_POP_REBALANCE else [])
        + orca.get_injectable("elcm_step_names")
        + [
            "elcm_home_based",  # sectors in elcm.home_based_random only
            "log_memory",  # after HLCM + ELCM
            "jobs_scaling_model",
        ]
        + (["job_rebalance"] if JOB_REBALANCE else [])
        + [
            "seed_new_gq_buildings",  # must run immediately before gq_pop_scaling_model
            "gq_pop_scaling_model",
            # "travel_model", #Fixme: on hold
        ],
        iter_vars=list(range(run_start + 1, final_year + 1)),
        data_out=data_out,
        out_base_tables=[
            "jobs",
            "base_job_space",
            "employment_sectors",
            "annual_relocation_rates_for_jobs",
            "households",
            "persons",
            "annual_relocation_rates_for_households",
            "buildings",
            "parcels",
            "zones",
            "semmcds",
            "counties",
            "target_res_vacancies_mcd",
            "target_nonres_vacancies_mcd",
            "building_sqft_per_job",
            "annual_employment_control_totals",
            "travel_data",
            "zoning",
            "large_areas",
            "building_types",
            "land_use_types",
            "employed_workers_rate",
            "transit_stops",
            "crime_rates",
            "schools",
            "points_of_interest_by_category",
            "group_quarters",
            "group_quarters_households",
            "group_quarters_control_totals",
            "annual_household_control_totals",
            "events_addition",
            "events_deletion",
            "refiner_events",
        ]
        # snapshot whichever HH-population target table is present (remi_pop_total
        # only exists in scenario runs)
        + [t for t in ("remi_hh_pop", "remi_pop_total") if orca.is_table(t)],
        out_run_tables=[
            "buildings",
            "jobs",
            "base_job_space",
            "parcels",
            "households",
            "persons",
            "group_quarters",
            "dropped_buildings",
        ],
        out_interval=1,
        compress=True,
    )


finally:
    # resumed run: add the earlier years from the checkpoint (also when the run stops, so
    # it can resume again from this h5). /base/ comes from the checkpoint too: this run
    # wrote it from the checkpoint-year tables
    if orca.get_injectable('use_checkpoint'):
        run_path = utils.get_runs_dir()
        hdf_path = os.path.join(run_path, orca.get_injectable('runnum_to_resume'))
        with pd.HDFStore(data_out, mode="a") as store_la, pd.HDFStore(hdf_path, "r") as old_result:
            have = set(store_la.keys())
            for k in old_result.keys():
                if k in have and not k.startswith('/base/'):
                    continue
                print('adding %s to output hdf from checkpoint...' % k)
                store_la[k] = old_result[k]

# load late because of introduce of new vars
import output_indicators
if RUN_OUTPUT_INDICATORS:
    # Indicators step from base_year by indicator_spacing and read final_year
    # directly (output_indicators.py:188, no fallback), so check both before
    # starting a long job that would otherwise die on a KeyError at the end.
    ind_years = list(range(base_year, final_year + 1, indicator_spacing))
    if ind_years[-1] != final_year:
        raise ValueError(
            "indicator_spacing %d does not divide %d->%d, so %d would be dropped "
            "from the indicators; use a spacing in %s"
            % (indicator_spacing, base_year, final_year, final_year,
               [s for s in (1, 5, 10) if (final_year - base_year) % s == 0])
        )
    with pd.HDFStore(data_out, mode="r") as _store:
        _have = {k.split("/")[1] for k in _store.keys()}
    _missing = [y for y in ind_years
                if str(y) not in _have and not (y == base_year and "base" in _have)]
    if _missing:
        raise ValueError(
            "%s has no snapshot for %s (indicator years %s); the run did not "
            "reach those years" % (data_out, _missing, ind_years)
        )
    print("running output_indicators for years", ind_years)
    output_indicators.main(
        data_out,
        base_year,
        final_year,
        spacing=indicator_spacing,
        upload_to_carto=upload_to_carto,
    )

utils.run_log(
    f"Total run time: {time.strftime('%H:%M:%S', time.gmtime(time.time() - start_time))}"
)

print("Simulation finished at %s. Total run time: %s" % (_eastern_now(), time.strftime('%H:%M:%S', time.gmtime(time.time() - start_time))))

# dir_out = data_out.replace('.h5', '')
# shutil.copytree(dir_out, '/mnt/hgfs/U/RDF2045/model_runs/' + os.path.basename(os.path.normpath(dir_out)))
# shutil.copy(data_out, '/mnt/hgfs/J')
