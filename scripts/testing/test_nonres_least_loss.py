"""Business least-loss pass and business cost-shifter switch (Dec 2026).

1. run_developer(profit="unprofitable") with job spaces: the pool holds only loss-making
   proposals, sized in job spaces (non_residential_sqft / sqft per job - current spaces), and
   none larger than the remaining target (+ the overshoot tolerance).
2. cost_shifter_callback: apply_non_residential false leaves business costs unchanged.
3. _nonres_group_passes: after a profit pass that fills its target, the later groups of the city
   still get their loss-making proposals (fix 2026-12-04).

Developer.pick is replaced by a stub that records the pool it gets, so no model state is needed.
"""

import os
from pathlib import Path

os.environ.setdefault(
    "SEMCOG_INPUT_DIR",
    str(Path(__file__).resolve().parents[3] / "d_drive/forecast_inputs/base_year"),
)

import numpy as np
import orca
import pandas as pd
import pytest

orca.add_injectable("data_out_dir", "/tmp/nonres_least_loss_test")

import models
from developer import develop

PARCELS = pd.Index([1, 2, 3], name="parcel_id")
# at 400 sqft per job: parcel 1 = 1,000 job spaces with the least loss per sqft,
# parcel 2 = 100 job spaces with a larger loss per sqft, parcel 3 = 100 job spaces, profitable
FEAS = pd.DataFrame({
    "form": ["warehouse"] * 3,
    "residential_sqft": [0.0] * 3,
    "non_residential_sqft": [400_000.0, 40_000.0, 40_000.0],
    "building_sqft": [400_000.0, 40_000.0, 40_000.0],
    "max_profit": [-1_000_000.0, -2_000_000.0, 1_000_000.0],
    "max_profit_far": [1.0, 0.5, 0.5],
}, index=PARCELS)


@pytest.fixture
def pool(monkeypatch):
    seen = []

    def fake_pick(self, profit_to_prob_func=None, custom_selection_func=None):
        seen.append(self.feasibility.copy())
        return None

    monkeypatch.setattr(develop.Developer, "pick", fake_pick)
    orca.add_injectable("year", 2026)
    orca.add_table("feasibility_city_1", FEAS)
    return seen


def _run(target, current=0):
    ones = pd.Series(1.0, index=PARCELS)
    return models.run_developer(
        target, "city_1", ["warehouse"], None, "job_spaces",
        ones * 100_000, ones * 1000, ones * current, "nonres_developer.yaml",
        profit_to_prob_func=lambda d: pd.Series(1.0 / len(d), index=d.index),
        bldg_sqft_per_job=400.0, profit="unprofitable")


def test_pool_is_loss_making_and_sized_in_job_spaces(pool):
    # target 100 job spaces, tolerance 0.25: parcel 1 (1,000) is too large, parcel 3 is profitable
    _run(100)
    assert len(pool) == 1
    assert pool[0].index.tolist() == [2]


def test_large_target_keeps_both_loss_proposals(pool):
    _run(2000)
    assert sorted(pool[0].index.tolist()) == [1, 2]


def test_current_spaces_are_subtracted(pool):
    # 950 current spaces: parcel 1 nets 50, parcel 2 nets nothing (-850)
    _run(100, current=950)
    assert pool[0].index.tolist() == [1]


def test_profit_pass_leaves_only_profitable_rows(pool):
    # the behavior _nonres_group_passes repairs: run_developer without profit saves the city
    # table filtered to max_profit > 0 (parcel 3)
    ones = pd.Series(1.0, index=PARCELS)
    models.run_developer(10, "city_1", ["warehouse"], None, "job_spaces", ones * 100_000,
                         ones * 1000, ones * 0, "nonres_developer.yaml", bldg_sqft_per_job=400.0)
    assert orca.get_table("feasibility_city_1").to_frame().index.tolist() == [3]


# two groups of one city: retail has a profitable proposal (fills its target), office only a
# loss-making one. The fake developer handles the table as run_developer does.
GROUPS = pd.DataFrame({"form": ["retail", "office", "office"], "spaces": [10, 10, 10],
                       "max_profit": [5.0, -1.0, -3.0]},
                      index=pd.Index([1, 2, 3], name="parcel_id"))


def _fake_develop(forms):
    def develop(target, record, profit=None, profit_to_prob_func=None):
        t = orca.get_table("feasibility_city_1").to_frame()
        if profit is None:
            t = t[t.max_profit > 0]                    # run_developer: profitable rows only
        f = t[t.form.isin(forms) & ((t.max_profit > 0) if profit is None else (t.max_profit <= 0))]
        f = f.sort_values("max_profit", ascending=False)
        built = f[f.spaces.cumsum().shift(fill_value=0) < target]
        if len(built):
            record.append(built.reset_index()[["parcel_id", "form"]])
        saved = t[~t.index.isin(built.index)] if profit is None else t  # profit set: built rows stay
        orca.add_table("feasibility_city_1", saved)
        return int(built.spaces.sum()), list(built.index)
    return develop


def _two_groups(least_loss):
    orca.add_table("feasibility_city_1", GROUPS)
    return [models._nonres_group_passes(_fake_develop([g]), 10, "feasibility_city_1", least_loss)
            for g in ("retail", "office")]


def test_later_group_keeps_least_loss_proposals():
    retail, office = _two_groups(least_loss=True)
    assert retail[0] == 10 and retail[4] is None        # profit pass filled: no least-loss pass
    assert office[0] == 10 and office[4] == 10          # office built from its loss-making proposal
    assert office[1] == [2]                             # the least loss first
    # built parcels are gone from the table for the later groups; the rest stays
    assert orca.get_table("feasibility_city_1").to_frame().index.tolist() == [3]


def test_least_loss_off_keeps_old_behavior():
    retail, office = _two_groups(least_loss=False)
    assert retail[0] == 10 and office[0] == 0 and office[4] is None


def _callback(apply_nonres):
    orca.add_injectable("year", 2030)
    orca.add_injectable("remi_pce_ratios", {2024: 1.0, 2025: 1.0, 2030: 1.0})
    orca.add_injectable("construction_cost_year", 2024)
    orca.add_injectable("remi_price_growth", False)
    orca.add_injectable("remi_base_year", 2025)
    orca.add_injectable("cost_shifters", {"calibration": {
        "calibration_geography_id": "city_id",
        "apply_non_residential": apply_nonres,
        "proforma_cost_shifters": {"non_residential": {7: 0.5}}}})
    df = pd.DataFrame({"city_id": [7, 8]}, index=pd.Index([10, 11], name="parcel_id"))
    return models.cost_shifter_callback(None, "warehouse", df, np.full((2, 2), 100.0))


def test_shifters_on_scale_business_costs():
    c = _callback(True)
    assert c[:, 0].tolist() == [50.0, 50.0]  # city 7: shifter 0.5
    assert c[:, 1].tolist() == [100.0, 100.0]  # city 8: no shifter


def test_shifters_off_leave_business_costs():
    assert (_callback(False) == 100.0).all()
