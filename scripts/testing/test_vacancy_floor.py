"""vacancy_floor.py: demolished space is not rebuilt, and the target never goes below the floor."""
import numpy as np
import pandas as pd
import pytest

import demolition_stock
import vacancy_floor as vf


def test_floor_rate_housing_and_nonres():
    assert vf.floor_rate([0.203, 0.04], 0.5, 0.05).tolist() == pytest.approx([0.1015, 0.05])
    assert vf.floor_rate([0.63], 0.5).tolist() == pytest.approx([0.315])


def test_highland_park_demolished_units_not_rebuilt_above_the_floor():
    # 2041 (run5079, no demolition floor): 4,486 households, 4,746 units (5.5% vacant),
    # 868 units demolished, target 20.3%. Without the floor the gap is about 15 units;
    # the vacancy is below the 10.15% floor, so the developer builds back to the floor.
    no_floor = vf.target_space(4486, 0.203, 868, 0.0)
    assert no_floor - 4746 == pytest.approx(4486 / 0.797 - 868 - 4746)
    assert no_floor - 4746 < 20
    t = vf.target_space(4486, 0.203, 868, 0.1015)
    assert t == pytest.approx(4486 / (1 - 0.1015))     # about 247 units above 4,746


def test_sterling_heights_retail_mall_not_rebuilt():
    # 2027: 7,650 jobs, 16,339 job spaces after 4,854 were demolished; target 63%
    t = vf.target_space(7650, 0.63, 4854, 0.315)
    assert t < 16339                                   # no gap: nothing is rebuilt
    assert 1 - 7650 / t == pytest.approx(0.5165, abs=1e-3)


def test_floor_binds_when_demolition_would_leave_no_vacancy():
    # 1,000 households; demolition removed so much that the target space falls below them
    t = vf.target_space(1000, 0.20, 1000, 0.10)
    assert t == pytest.approx(1000 / 0.9)              # held at the 10% floor


def test_floor_above_target_does_not_raise_the_target():
    # tight city: target 4%, floor 5% (min); the target, not the floor, applies
    assert vf.target_space(1000, 0.04, 0, 0.05) == pytest.approx(1000 / 0.96)


def test_demolished_space_counts_demolition_steps_only():
    dropped = pd.DataFrame({
        "step": ["scored_demolition_events", "scheduled_demolition_events", "developer_redevelopment",
                 "scored_demolition_events"],
        "city_id": [1, 1, 1, 2], "residential_units": [10, 5, 7, 0],
        "building_type_id": [81, 21, 21, 23], "non_residential_sqft": [0.0, 5000.0, 9000.0, 4000.0]})
    assert vf.demolished_units(dropped).to_dict() == {1: 15, 2: 0}
    js = vf.demolished_job_spaces(dropped, pd.Series({21: 500.0, 23: 400.0}),
                                  {21: "retail", 23: "office"})
    assert js.to_dict() == {(1, "retail"): 10.0, (2, "office"): 10.0}


def test_rebuild_share_counts_part_of_scored_demolition_only():
    # scheduled 5,000 sqft retail (10 spaces) stays in full; scored 4,000 sqft office (10 spaces) counts 1 - 0.75
    dropped = pd.DataFrame({
        "step": ["scheduled_demolition_events", "scored_demolition_events", "scored_demolition_events"],
        "city_id": [1, 2, 1], "residential_units": [0, 0, 0],
        "building_type_id": [21, 23, 21], "non_residential_sqft": [5000.0, 4000.0, 2000.0]})
    js = vf.demolished_job_spaces(dropped, pd.Series({21: 500.0, 23: 400.0}),
                                  {21: "retail", 23: "office"}, rebuild_share=0.75)
    assert js.to_dict() == {(1, "retail"): 11.0, (2, "office"): 2.5}
    # the target space then rises by the rebuilt part: 100 jobs, 40% target vacancy
    assert vf.target_space(100, 0.4, js[(2, "office")], 0.0) == pytest.approx(100 / 0.6 - 2.5)


def test_demolition_cap_stops_at_the_floor():
    # 4,746 units, 260 vacant (5.5%), floor 10.15%: no unit may be removed
    assert demolition_stock.floor_cap(260, 4746, 0.1015) == 0
    # 5,614 units, 1,141 vacant (20.3%): removing x vacant units stops at the floor
    x = demolition_stock.floor_cap(1141, 5614, 0.1015)
    assert (1141 - x) / (5614 - x) == pytest.approx(0.1015, abs=1e-3)


def test_nonres_target_floor_cap():
    # city 1: retail 1,000 spaces / 500 jobs (target 0.40), office 1,000 spaces / 700 jobs (target 0.20);
    # 10 sqft per space. City target = 0.30, vacancy = 0.40, so 1,000 - (0.30 x 2,000) = 400 vacant spaces
    # above the floor can go: (800 - 0.30 x 2,000) / 0.70 = 285.7 spaces = 2,857 sqft.
    b = pd.DataFrame({"city_id": [1, 1, 2, 3], "building_type_id": [23, 21, 23, 99],
                      "job_spaces": [1000, 1000, 100, 50], "non_residential_sqft": [10000, 10000, 1000, 500]},
                     index=[10, 11, 12, 13])
    jobs = pd.Series({10: 500, 11: 700, 12: 95})
    tgt = pd.Series({(1, "retail"): 0.40, (1, "office"): 0.20, (2, "retail"): 0.30})
    groups = {23: "retail", 21: "office"}
    cap = vf.nonres_target_floor_cap(b, jobs, tgt, groups)
    assert cap.job_spaces[1] == pytest.approx((800 - 0.30 * 2000) / 0.70)
    assert cap.sqft[1] == pytest.approx((800 - 0.30 * 2000) / 0.70 * 10)
    assert cap.job_spaces[2] == 0                       # 5% vacant, below its 30% target: no demolition
    assert 3 not in cap.index                           # type outside the form groups: no cap (inf in the model)
    loose = vf.nonres_target_floor_cap(b, jobs, tgt, groups, tolerance=0.30)
    assert loose.sqft[2] == pytest.approx((5 - 0.0) / 1.0 * 10)   # floor 0: all vacant spaces may go


def test_space_cap_holds_the_floor_with_mixed_sqft_per_space():
    # retail 500 sqft per job space, office 200: the city mean (350) understates the job spaces
    # that office demolition removes per sqft. City: 2,000 spaces, 1,200 jobs, target 30%.
    b = pd.DataFrame({"city_id": 1, "building_type_id": [23] + [21] * 31,
                      "job_spaces": [1000, 700] + [10] * 30,
                      "non_residential_sqft": [500_000, 140_000] + [2_000] * 30},
                     index=range(32))
    jobs = pd.Series({0: 500, 1: 700})                  # the 30 small office buildings are vacant
    tgt = pd.Series({(1, "retail"): 0.30, (1, "office"): 0.30})
    groups = {23: "retail", 21: "office"}
    cap = vf.nonres_target_floor_cap(b, jobs, tgt, groups)
    picked = b.iloc[2:]                                 # the selection order of the score
    vac = lambda gone: (800 - gone.job_spaces.sum()) / (2000 - gone.job_spaces.sum())  # noqa: E731
    by_sqft = picked[picked.non_residential_sqft.cumsum() <= cap.sqft[1]]
    assert vac(by_sqft) < 0.30                          # the sqft budget alone crosses the floor
    kept = vf.trim_to_space_cap(picked, cap.job_spaces[1], groups)
    assert vac(kept) >= 0.30                            # the job-space budget holds it
    assert vac(picked.iloc[:len(kept) + 1]) < 0.30      # and keeps all it can
    other = picked.assign(building_type_id=99)          # types outside the groups count 0 spaces
    assert len(vf.trim_to_space_cap(other, cap.job_spaces[1], groups)) == len(other)
