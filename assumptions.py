import os
import yaml
import shutil
import random
import pandas as pd
import numpy as np
import orca
import verify_data_structure
import checkpoint_targets
import resume_state
import utils
import input_paths

# pandas 3 infers string columns as StringDtype by default, which PyTables
# cannot serialize to HDF5. Revert to object-backed strings for compatibility.
pd.options.future.infer_string = False


@orca.injectable("year")
def year():
    default_year = 2020
    try:
        iter_var = orca.get_injectable("iter_var")
        if iter_var is not None:
            return iter_var
        else:
            return default_year
    except:
        return default_year


orca.add_injectable("transcad_available", False)

# maps building type ids to general building types; reduces dimensionality

# keys: binging type
# vause: network filter landues general_type
orca.add_injectable(
    "building_type_map",
    {
        11: "Institutional",
        13: "Institutional",
        14: "Institutional",
        21: "Retail",
        23: "Office",
        31: "Industrial",
        32: "Industrial",
        33: "Industrial",
        41: "TCU",
        42: "TCU",
        51: "Medical",
        52: "Medical",
        53: "Medical",
        61: "Entertainment",
        63: "Hospitality",
        65: "Hospitality",
        71: "Agricultural",
        81: "Residential",
        82: "Residential",
        83: "Residential",
        84: "Residential",
        91: "Entertainment",
        92: "Institutional",
        93: "Institutional",
        94: "Institutional",
        95: "TCU",
        96: "Industrial",
    },
)

###

##current building types
##

###


# this maps building "forms" from the developer model
# to building types so that when the developer builds a
# "form" this can be converted for storing as a type
# in the building table - in the long run, the developer
# forms and the building types should be the same and the
# developer model should account for the differences

# keys: from proforma forms
# valus: biling typs aplyed to parcelses
orca.add_injectable(
    "form_to_btype",
    {
        "retail":           [21],
        "office":            [23],
        "manufacturing":    [31],
        "wholesale":        [32],
        "warehouse":        [33],
        "health-care":      [51],
        "hospital":         [52],
        "residential-care": [53],
        "leisure":          [61],
        "hotel":            [63],
        "restaurant":       [65],
        "single-family":    [81],
        "condo":            [82],
        "apartment":        [83],
        "theater":          [91],
    },
)

# keys: from proforma forms
# values: zoning.future_use categories the form may be built on. Replaces the
# per-building-type type* zoning columns, which the 2055 zoning table dropped.
# Planned use keeps vacant land developable; current land use does not.
orca.add_injectable(
    "form_to_future_use",
    {
        "retail":           ["COMMERCIAL", "MIXED USE"],
        "office":           ["OFFICE", "COMMERCIAL", "MIXED USE"],
        "manufacturing":    ["INDUSTRIAL"],
        "wholesale":        ["INDUSTRIAL"],
        "warehouse":        ["INDUSTRIAL"],
        "health-care":      ["INSTITUTIONAL", "MIXED USE"],
        "hospital":         ["INSTITUTIONAL"],
        "residential-care": ["INSTITUTIONAL", "MIXED USE"],
        "leisure":          ["COMMERCIAL", "MIXED USE", "PARK AND OPEN SPACE"],
        "hotel":            ["COMMERCIAL", "MIXED USE"],
        "restaurant":       ["COMMERCIAL", "MIXED USE"],
        "single-family":    ["RESIDENTIAL", "MIXED USE"],
        "condo":            ["RESIDENTIAL", "MIXED USE"],
        "apartment":        ["RESIDENTIAL", "MIXED USE"],
        "theater":          ["COMMERCIAL", "MIXED USE"],
    },
)

#proforma forms → nodes_walk price column → buildings table btypes & price field
orca.add_injectable(
    "btype_form_map",
    {
        "residential": {
            "btypes":     [81, 82, 83, 84],
            "price_col":  "sqft_price_res",
            "forms":      ["apartment", "condo", "single-family"],
        },
        "retail": {
            "btypes":     [21],
            "price_col":  "sqft_price_nonres",
            "forms":      ["retail"],
        },
        "office": {
            "btypes":     [23],
            "price_col":  "sqft_price_nonres",
            "forms":      ["office"],
        },
        "industrial": {
            "btypes":     [31, 32, 33, 96],
            "price_col":  "sqft_price_nonres",
            "forms":      ["manufacturing", "wholesale", "warehouse"],
        },
        "medical": {
            "btypes":     [51, 52, 53],
            "price_col":  "sqft_price_nonres",
            "forms":      ["health-care", "hospital", "residential-care"],
        },
        "entertainment": {
            "btypes":     [61, 91],
            "price_col":  "sqft_price_nonres",
            "forms":      ["leisure", "theater"],
        },
        "hospitality": {
            "btypes":     [63, 65],
            "price_col":  "sqft_price_nonres",
            "forms":      ["hotel", "restaurant"],
        },
    },
)

@orca.injectable("res_forms")
def res_forms(btype_form_map):
    return btype_form_map["residential"]["forms"]


@orca.injectable("nonres_forms")
def nonres_forms(btype_form_map):
    # No "hospital": only scheduled events build hospitals. Hospital jobs
    # (sector 15) are placed only by jobs_scaling_model, which never fills a new
    # building. The form stays in btype_form_map for feasibility prices.
    return [f for col, v in btype_form_map.items() if col != "residential"
            for f in v["forms"] if f != "hospital"]


# Run-level random seed (single source of truth). A run script may set the
# `random_seed` injectable before importing models (test_forecast_2050.py does);
# default 271828 preserves prior behavior, None draws a fresh seed here. The
# global NumPy RNG is seeded for any steps still drawing from it; steps using
# utils.get_rng(...) get independent per-(step, year, segment) streams derived
# from the same seed. See the model wiki "Reproducibility & Random Seeds".
seed = orca.get_injectable("random_seed") if orca.is_injectable("random_seed") else 271828
if seed is None:
    seed = int(np.random.SeedSequence().entropy & 0xFFFFFFFF)
orca.add_injectable("random_seed", seed)  # store the resolved concrete value
print("using random_seed", seed)
random.seed(seed)
np.random.seed(seed)
utils.run_log(f"random_seed: {seed}")

working_store = 'data/checkpoint_store.h5'

def load_latest_input_hdf():
    data_path = r"/mnt/hgfs/urbansim/RDF2050/model_inputs/base_hdf"
    if os.path.exists(data_path) == False:
        data_path = "/home/da/share/U_RDF2050/model_inputs/base_hdf"
    hdf_list = [
        (data_path + "/" + f)
        for f in os.listdir(data_path)
        if ("forecast_data_input" in f) & (f[-3:] == ".h5")
    ]
    hdf_last = max(hdf_list, key=os.path.getctime)
    hdf_last = input_paths.BASE_HDF
    utils.run_log(f"Data: {hdf_last}")

    return hdf_last

def load_last_checkpoint(runnum):
    # example runnum run1001.h5
    run_path = utils.get_runs_dir()
    hdf_path = os.path.join(run_path, runnum)
    utils.run_log(f"Loading checkpoint data: {hdf_path}")
    saved_run = pd.HDFStore(hdf_path, "r")
    return saved_run

def update_store_from_checkpoint(store, checkpoint):
    tbs_to_update = [
        "buildings",
        "jobs",
        "parcels",
        "households",
        "persons",
        "group_quarters",
        "dropped_buildings",
        "bg_hh_increase",
    ]
    # get the last year finished
    year = max([int(k.split('/')[1]) for k in checkpoint.keys()
                if k.split('/')[1].isdigit()])
    # base-year targets of the HLCM tract calibrator, fill prior and ELCM building-type matrix
    # (models.init_taz_hlcm_trend_by_year uses them instead of rebuilding from this year)
    targets = checkpoint_targets.read(checkpoint)
    if targets is not None:
        orca.add_injectable('checkpoint_base_targets', targets)
        print("Loaded base-year targets from checkpoint: " + ", ".join(checkpoint_targets.NAMES))
    # base LA prices of models.real_estate_adjustment (captured in the first simulation year);
    # without them the resume year would become the price base
    if '/remi_base_la_prices' in checkpoint.keys():
        base = checkpoint['remi_base_la_prices']
        orca.add_injectable('remi_base_la_prices', {int(la): float(v) for la, v in base.items()})
        print("Loaded base LA prices from checkpoint: "
              + str({int(la): round(float(v), 1) for la, v in base.items()}))
    else:
        print("WARNING: checkpoint has no remi_base_la_prices; real_estate_adjustment will "
              "re-anchor prices to the resume year (about 4% lower by 2035)")
    # TAZ trend history and developer city momentum (resume_state.py); a checkpoint written
    # before them resumes as before (both rebuilt from the checkpoint year)
    state = resume_state.read(checkpoint)
    orca.add_injectable('checkpoint_resume_state', state)
    if state:
        print("Loaded run state from checkpoint: " + ", ".join(sorted(state)))
    else:
        print("WARNING: checkpoint has no /%s; the TAZ trend and the developer city momentum "
              "start again from the checkpoint year" % resume_state.GROUP)
    orca.add_injectable('checkpoint_year', year)
    for k in checkpoint.keys():
        if "/%s/" % year not in k:
            continue
        tb = k.split('/')[-1]
        if tb not in tbs_to_update:
            continue
        print("Loading table %s from checkpoint year %s..." % (tb, year))
        if tb in store:
            cols = store[tb].columns
            dtypes = store[tb].dtypes
            ckpt_df = checkpoint[k]
            # Enforce base-store dtypes for common columns, but keep all
            # columns from checkpoint (e.g. sqft_price_res computed at runtime)
            common_cols = cols[cols.isin(ckpt_df.columns)]
            ckpt_df[common_cols] = ckpt_df[common_cols].astype(dtypes[common_cols])
            store[tb] = ckpt_df
        else:
            store[tb] = checkpoint[k]
    return store

# Building types blocked from demolition and the LCMs (sp_filter = -1).
# Set at data load (dataset.buildings) and on new buildings each year
# (models.update_sp_filter).
PROTECTED_BTYPES = {
    11: "Educational",
    13: "Religious and Civic",
    14: "Governmental",
    52: "Hospital",
    92: "Library",
    93: "Dormitory Quarters",
    94: "Death Care Services",
    95: "Parking Garage",
    96: "Data Center",
}
# 53 Residential Care Facility is not protected: its jobs (mostly sector 14)
# are not refilled by jobs_scaling_model, and the developer builds this type.

### Transportation accessibility variables
NEAR_MAX_VARS = {
    "walk": {
        "indicator_table": "accessibility_walk_indicator_by_parcel",
        "fillna_val": 95.0,
        "column_names": [
            "hospitals_walk_near_max90",
            "urgent_cares_walk_near_max90",
            "health_centers_walk_near_max90",
            "all_healthcare_walk_near_max90",
            "grocery_stores_walk_near_max90",
            "libraries_walk_near_max90",
            "parks_local_walk_near_max90",
            "parks_bike_walk_near_max90",
            "parks_school_walk_near_max90",
            "parks_local_school_walk_near_max90",
            "schools_k8_walk_near_max90",
            "schools_912_walk_near_max90",
            "pharmacies_walk_near_max90",
            "childcare_walk_near_max90",
            "fire_stations_walk_near_max90",
            "fixed_route_bus_walk_near_max90",
            "american_job_centers_walk_near_max90",
            "community_colleges_walk_near_max90",
            "passenger_train_stations_walk_near_max90",
        ]
    },
    "bike": {
        "indicator_table": "accessibility_bike_indicator_by_parcel",
        "fillna_val": 125.0,
        "column_names": [
            "hospitals_bike_near_max120",
            "urgent_cares_bike_near_max120",
            "health_centers_bike_near_max120",
            "all_healthcare_bike_near_max120",
            "grocery_stores_bike_near_max120",
            "libraries_bike_near_max120",
            "parks_local_bike_near_max120",
            "parks_bike_bike_near_max120",
            "parks_school_bike_near_max120",
            "parks_local_school_bike_near_max120",
            "schools_k8_bike_near_max120",
            "schools_912_bike_near_max120",
            "pharmacies_bike_near_max120",
            "childcare_bike_near_max120",
            "fire_stations_bike_near_max120",
            "fixed_route_bus_bike_near_max120",
            "american_job_centers_bike_near_max120",
            "community_colleges_bike_near_max120",
            "passenger_airports_bike_near_max120",
            "passenger_train_stations_bike_near_max120",
        ]
    },
    "drive": {
        "indicator_table": "accessibility_drive_indicator_by_parcel",
        "fillna_val": 155.0,
        "column_names": [
            "hospitals_drive_near_max150",
            "urgent_cares_drive_near_max150",
            "health_centers_drive_near_max150",
            "all_healthcare_drive_near_max150",
            "grocery_stores_drive_near_max150",
            "libraries_drive_near_max150",
            "parks_vehicle_drive_near_max150",
            "schools_k8_drive_near_max150",
            "schools_912_drive_near_max150",
            "pharmacies_drive_near_max150",
            "childcare_drive_near_max150",
            "fire_stations_drive_near_max150",
            "american_job_centers_drive_near_max150",
            "community_colleges_drive_near_max150",
            "passenger_airports_drive_near_max150",
            "passenger_train_stations_drive_near_max150",
        ]
    }
}

# Variables for 'cumulative' and 'gravity' accessibility (fillna_value is 0)
CUMULATIVE_VARS = {
    "walk": {
        "indicator_table": "accessibility_walk_indicator_by_parcel",
        "fillna_val": 0,
        "column_names": [
            "jobs_walk_cumulative_5min", "jobs_walk_cumulative_10min",
            "jobs_walk_cumulative_15min", "jobs_walk_cumulative_30min",
            "fixed_route_bus_weekday_walk_10min", "fixed_route_bus_weekend_walk_10min"
        ]
    },
    "bike": {
        "indicator_table": "accessibility_bike_indicator_by_parcel",
        "fillna_val": 0,
        "column_names": [
            "jobs_bike_cumulative_5min", "jobs_bike_cumulative_10min",
            "jobs_bike_cumulative_15min", "jobs_bike_cumulative_30min",
            "fixed_route_bus_weekday_bike_10min", "fixed_route_bus_weekend_bike_10min"
        ]
    },
    "drive": {
        "indicator_table": "accessibility_drive_indicator_by_parcel",
        "fillna_val": 0,
        "column_names": [
            "jobs_drive_cumulative_10min", "jobs_drive_cumulative_15min",
            "jobs_drive_cumulative_20min", "jobs_drive_cumulative_25min",
            "jobs_drive_cumulative_30min", "jobs_drive_cumulative_45min",
            "jobs_drive_gravity_90min"
        ]
    }
}
orca.add_injectable("NEAR_MAX_VARS", NEAR_MAX_VARS)
orca.add_injectable("CUMULATIVE_VARS", CUMULATIVE_VARS)

# Travel survey data folder — update path before use
# Expected files: hh.csv, person.csv, trip.csv, linked_trip.csv, vehicle.csv, day.csv, tour.csv
orca.add_injectable("travel_survey_path", input_paths.TRAVEL_SURVEY_DIR)

def verify():
    # load latest input hdf
    # hdf_last = load_latest_input_hdf()
    hdf_last = input_paths.BASE_HDF
    orca.add_injectable("input_hdf_path", hdf_last)
    hdf_store = pd.HDFStore(hdf_last, "r")
    # hdf = pd.HDFStore(data_path + "/" +"forecast_data_input_091422.h5", "r")
    print("HDF data: ", hdf_last)

    if orca.is_injectable('use_checkpoint') and orca.get_injectable('use_checkpoint'):
        # copy input hdf
        shutil.copy(hdf_last, working_store)
        hdf_store.close()
        hdf_store = pd.HDFStore(working_store, 'a')
        # load from the last check point
        saved_runnum = orca.get_injectable('runnum_to_resume')
        saved_run = load_last_checkpoint(saved_runnum)
        hdf_store = update_store_from_checkpoint(hdf_store, saved_run)

    # Save an input-HDF schema snapshot with the run metadata.
    if not orca.is_injectable("data_out_dir"):
        raise RuntimeError(
            "data_out_dir must be configured before loading the input HDF; "
            "input_hdf_schema_snapshot.yaml is written only to the run output folder."
        )
    data_out_dir = orca.get_injectable("data_out_dir")
    os.makedirs(data_out_dir, exist_ok=True)
    schema_snapshot = verify_data_structure.yaml_from_store(hdf_store)
    schema_snapshot_path = os.path.join(
        data_out_dir,
        "input_hdf_schema_snapshot.yaml",
    )
    with open(schema_snapshot_path, "w") as out:
        out.write(schema_snapshot)

    return hdf_store


orca.add_injectable("store", verify())
