"""Vacancy floor and demolished space, shared by the demolition and developer steps.
Plain pandas functions, no orca.

Demolition of mostly empty buildings lowers a city's vacancy, and the developer does
not rebuild that space: the target space is reduced by the space demolished since the
base year. A floor keeps weak markets from sliding to 0% vacancy: demolition stops at
it, and the developer target never goes below it.

    housing:          floor = max(min, share x base-year vacancy)
    nonres job space: floor = share x base-year vacancy
"""
import numpy as np
import pandas as pd

# demolition steps whose removals are not rebuilt (developer redevelopment replaces
# a building on the same parcel and is not counted)
DEMOLITION_STEPS = ("scheduled_demolition_events", "scored_demolition_events")


def floor_rate(base_vacancy, share, min_rate=0.0):
    """Vacancy floor from the base-year vacancy."""
    return np.maximum(min_rate, share * np.asarray(base_vacancy, float))


def target_space(agents, target_vacancy, demolished, floor):
    """Target space with demolished space not rebuilt, never below the floor vacancy.

    A floor above the target vacancy is not used (it would build beyond the target).
    """
    agents = np.asarray(agents, float)
    tv = np.asarray(target_vacancy, float)
    f = np.minimum(np.asarray(floor, float), tv)
    return np.maximum(agents / (1 - tv) - np.asarray(demolished, float), agents / (1 - f))


def demolished_units(dropped):
    """Housing units removed by demolition per city_id."""
    d = dropped[dropped["step"].isin(DEMOLITION_STEPS)]
    return d.groupby("city_id")["residential_units"].sum()


def demolished_job_spaces(dropped, sqft_per_job, btype_group, rebuild_share=0.0):
    """Job spaces removed by demolition per (city_id, form group).

    Job spaces = non_residential_sqft / sqft per job of the building type
    (dropped_buildings has no job_spaces for scheduled events).
    btype_group: building_type_id -> form group.
    rebuild_share: part of the scored demolition the developer may build again; only
    (1 - rebuild_share) of it is counted. Scheduled demolition is always counted in full.
    """
    d = dropped[dropped["step"].isin(DEMOLITION_STEPS) & (dropped["non_residential_sqft"] > 0)]
    spaces = (d["non_residential_sqft"] / d["building_type_id"].map(sqft_per_job)).replace(
        [np.inf, -np.inf], np.nan).fillna(0)
    spaces = spaces.where(d["step"] != "scored_demolition_events", spaces * (1.0 - rebuild_share))
    group = d["building_type_id"].map(btype_group)
    return spaces.groupby([d["city_id"], group]).sum()


def nonres_target_floor_cap(b, nonhome_jobs, target_year, btype_group, tolerance=0.0):
    """Business job spaces per city that scored demolition may remove before the city's job-space
    vacancy falls below its target vacancy minus a tolerance (mirror of the housing floor).
    Jobs in removed buildings count as staying in the city (they are placed again), which
    keeps the floor on the safe side.

    The measure is the developer's: job spaces of the buildings in the form groups, and the
    non-home-based jobs in those buildings; the city target is the job-space-weighted mean of
    its group targets. Cities without a group target get no cap (inf).

    b: buildings with city_id, building_type_id, job_spaces, non_residential_sqft.
    nonhome_jobs: non-home-based jobs per building_id. target_year: target vacancy of the year,
    indexed (city_id, form group). btype_group: building_type_id -> form group.
    Returns a frame by city_id: job_spaces = the budget (exact; trim_to_space_cap applies it to
    the selected buildings) and sqft = the budget at the city's mean sqft per job space (an
    approximate volume target only: denser buildings remove more job spaces per sqft).
    """
    g = b[b["building_type_id"].isin(list(btype_group))].copy()
    g["form"] = g["building_type_id"].map(btype_group)
    g["jobs"] = nonhome_jobs.reindex(g.index).fillna(0)
    by = g.groupby(["city_id", "form"])[["job_spaces", "jobs", "non_residential_sqft"]].sum()
    by["tv"] = target_year.reindex(by.index)
    by = by[by["tv"].notna() & (by["job_spaces"] > 0)]
    by["tvs"] = by["tv"] * by["job_spaces"]
    c = by.groupby(level="city_id")[["job_spaces", "jobs", "non_residential_sqft", "tvs"]].sum()
    f = (c["tvs"] / c["job_spaces"] - tolerance).clip(lower=0)
    vacant = (c["job_spaces"] - c["jobs"]).clip(lower=0)
    cap_spaces = ((vacant - f * c["job_spaces"]) / (1 - f)).clip(lower=0)
    return pd.DataFrame({"job_spaces": cap_spaces,
                         "sqft": cap_spaces * c["non_residential_sqft"] / c["job_spaces"]})


def trim_to_space_cap(sampled, cap_spaces, btypes):
    """Selected buildings, in selection order, kept while their job spaces stay within the
    city's budget (nonres_target_floor_cap job_spaces). Only building types in btypes count
    (the vacancy measure covers the form groups); other types count 0 job spaces."""
    js = sampled["job_spaces"].where(sampled["building_type_id"].isin(list(btypes)), 0)
    return sampled[js.cumsum() <= cap_spaces]
