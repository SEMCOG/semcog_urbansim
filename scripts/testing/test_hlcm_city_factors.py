"""HLCM city factors (net-change calibration): a csv in configs named by
models.hlcm.calibration.city_factors; off when the setting is empty."""

import orca
import pandas as pd
import pytest

import lcm_utils


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    lcm_utils._CITY_FACTORS.clear()
    monkeypatch.setattr(lcm_utils.misc, "configs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(lcm_utils.utils, "run_log", lambda *a, **k: None)
    orca.add_injectable("hlcm_model_path", "/models/models_A/")
    yield
    lcm_utils._CITY_FACTORS.clear()


def _write(tmp_path, model="models_A"):
    pd.DataFrame({"city_id": [4130, 4005], "factor": [0.9, 1.2], "hlcm_model": model}).to_csv(
        tmp_path / "hlcm_city_factors.csv", index=False)


def test_off_when_setting_empty(monkeypatch):
    monkeypatch.setenv("SEMCOG_HLCM_CITY_FACTORS", "/no/such/file.csv")   # no longer read
    assert lcm_utils._hlcm_city_factors({}) is None
    assert lcm_utils._hlcm_city_factors({"city_factors": ""}) is None


def test_read_from_configs_folder(tmp_path, capsys):
    _write(tmp_path)
    f = lcm_utils._hlcm_city_factors({"city_factors": "hlcm_city_factors.csv"})
    assert f.to_dict() == {4130: 0.9, 4005: 1.2}
    assert "WARNING" not in capsys.readouterr().out


def test_warns_when_model_set_differs(tmp_path, capsys):
    _write(tmp_path, model="models_OLD")
    lcm_utils._hlcm_city_factors({"city_factors": "hlcm_city_factors.csv"})
    assert "WARNING: factors calibrated for HLCM models_OLD, this run uses models_A" in capsys.readouterr().out


def test_missing_named_file_stops():
    with pytest.raises(FileNotFoundError):
        lcm_utils._hlcm_city_factors({"city_factors": "no_such.csv"})


def test_repo_file_matches_model_structure():
    # the shipped setting names a file that exists in the repo configs, with the required columns
    import os
    import yaml
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg = yaml.safe_load(open(os.path.join(repo, "configs", "model_structure.yaml")))
    name = cfg["models"]["hlcm"]["calibration"].get("city_factors")
    if name:
        df = pd.read_csv(os.path.join(repo, "configs", name))
        assert {"city_id", "factor", "hlcm_model"} <= set(df.columns)
        assert df.city_id.is_unique and (df.factor > 0).all()


def test_city_factor_in_log_scores_moves_stratified_counts():
    # stratified placement: the per-tract counts follow the log-score mass, so the
    # city factor (added to the log scores) must shift slots toward the favored city
    from lcm_utils import _hlcm_stratified_counts
    import numpy as np
    tracts = np.array([1] * 50 + [2] * 50)          # tract 1 in city A, tract 2 in city B
    ls = np.zeros(100)
    base, _ = _hlcm_stratified_counts(tracts, ls, pd.Series({1: 1.0, 2: 1.0}), 20)
    city = np.where(tracts == 1, np.log(2.0), 0.0)  # city A factor 2
    tilt, _ = _hlcm_stratified_counts(tracts, ls + city, pd.Series({1: 1.0, 2: 1.0}), 20)
    assert base[1] == 10 and tilt[1] > base[1]


def test_yearly_columns_pick_latest_year_not_after(tmp_path):
    pd.DataFrame({"city_id": [4130, 4005], "factor": [0.9, 1.2], "hlcm_model": "models_A",
                  "f2026": [0.9, 1.2], "f2031": [0.5, 2.0], "f2040": [1.0, 1.0]}).to_csv(
        tmp_path / "hlcm_city_factors.csv", index=False)
    cfg = {"city_factors": "hlcm_city_factors.csv"}
    assert lcm_utils._hlcm_city_factors(cfg).to_dict() == {4130: 0.9, 4005: 1.2}         # no year: factor
    assert lcm_utils._hlcm_city_factors(cfg, 2026).name == "f2026"
    assert lcm_utils._hlcm_city_factors(cfg, 2030).name == "f2026"
    assert lcm_utils._hlcm_city_factors(cfg, 2031).to_dict() == {4130: 0.5, 4005: 2.0}
    assert lcm_utils._hlcm_city_factors(cfg, 2039).name == "f2031"
    assert lcm_utils._hlcm_city_factors(cfg, 2055).name == "f2040"
    assert lcm_utils._hlcm_city_factors(cfg, 2020).name == "f2026"                          # before the first


def test_without_yearly_columns_year_is_ignored(tmp_path):
    _write(tmp_path)
    f = lcm_utils._hlcm_city_factors({"city_factors": "hlcm_city_factors.csv"}, 2040)
    assert f.to_dict() == {4130: 0.9, 4005: 1.2}


# ---- city target feedback (models.hlcm.calibration.city_target_feedback) ------------------
@pytest.fixture
def feedback_world(tmp_path, monkeypatch):
    """Units A (cities 1, 2), B (3), D (5) and the small unit C (4). End of 2030 in the run h5:
    A 1000, B 1000, D 1000, C 100 households; now (2031, after removals): A 950, B 960, D 990, C 95."""
    lcm_utils._CITY_FEEDBACK.clear()
    # empty orca registries for this test (restored after it): columns or injectables that
    # other test modules register (e.g. a computed buildings.city_id) must not apply here
    for name in ("_TABLES", "_COLUMNS", "_BROADCASTS", "_INJECTABLES",
                 "_TABLE_CACHE", "_COLUMN_CACHE", "_INJECTABLE_CACHE"):
        monkeypatch.setattr(orca.orca, name, {})
    cities = {1: "A", 2: "A", 3: "B", 4: "C", 5: "D"}
    pd.DataFrame({"city_id": list(cities), "unit_id": list(cities.values()),
                  "t2030": [1020, 1020, 980, 100, 1003], "t2031": [1120, 1120, 1000, 100, 1010]}
                 ).to_csv(tmp_path / "targets.csv", index=False)
    bld = pd.DataFrame({"city_id": [1, 2, 3, 4, 5]}, index=pd.Index([10, 20, 30, 40, 50], name="building_id"))
    end = pd.Series([10] * 600 + [20] * 400 + [30] * 1000 + [40] * 100 + [50] * 1000, name="building_id")
    now = pd.Series([10] * 560 + [20] * 390 + [30] * 960 + [40] * 95 + [50] * 990 + [-1] * 300,
                    name="building_id")
    h5 = str(tmp_path / "run9999.h5")
    with pd.HDFStore(h5, "w") as st:
        st["/2030/households"] = end.to_frame()
        st["/2030/buildings"] = bld
    orca.add_table("buildings", bld)
    orca.add_table("households", now.to_frame())
    orca.add_injectable("run_h5", h5)
    orca.add_injectable("data_out_dir", str(tmp_path / "run9999"))
    yield {"targets": "targets.csv"}
    lcm_utils._CITY_FEEDBACK.clear()
    for k in ("run_h5", "data_out_dir"):
        orca.orca._INJECTABLES.pop(k, None)


def test_feedback_off_when_setting_empty():
    assert lcm_utils._city_target_feedback({}, 2031) is None
    assert lcm_utils._city_target_feedback({"city_target_feedback": {"targets": ""}}, 2031) is None


def test_feedback_steers_toward_targets(feedback_world, tmp_path):
    m = lcm_utils._city_target_feedback({"city_target_feedback": feedback_world}, 2031)
    k = 1 / 0.65
    # A: drift +20 (band 5 -> 15), expected 1120 - 950 - 20 = 150, eps 9.5
    assert m[1] == m[2] == pytest.approx(((150 + 15 + 9.5) / (150 + 9.5)) ** k)
    # B: drift -20 (band 5 -> -15), expected 1000 - 960 + 20 = 60, eps 9.6
    assert m[3] == pytest.approx(((60 - 15 + 9.6) / (60 + 9.6)) ** k)
    assert m[1] > 1 > m[3]
    assert m[5] == 1.0          # D: drift +3 inside the band
    assert m[4] == 1.0          # C: under min_households
    diag = pd.read_csv(tmp_path / "run9999" / "city_feedback" / "2031.csv", index_col="unit_id")
    assert diag.loc["A", "drift"] == 20 and diag.loc["A", "hh_now"] == 950


def test_feedback_small_units_first(feedback_world, tmp_path):
    """min_households 0 steers the small unit C; a smaller eps_min makes it react more"""
    t = pd.read_csv(tmp_path / "targets.csv")
    t.loc[t.unit_id == "C", ["t2030", "t2031"]] = 102     # C: end of 2030 100 -> drift +2, band 0.5
    t.to_csv(tmp_path / "targets.csv", index=False)
    k = 1 / 0.65
    expected = 102 - 95 - 2                              # target - households now - drift
    for eps_min, eps in ((1, 1.0), (5, 5.0)):
        lcm_utils._CITY_FEEDBACK.clear()
        cfg = {"city_target_feedback": {**feedback_world, "min_households": 0, "eps_min": eps_min}}
        m = lcm_utils._city_target_feedback(cfg, 2031)
        assert m[4] == pytest.approx(((expected + 1.5 + eps) / (expected + eps)) ** k)
    lcm_utils._CITY_FEEDBACK.clear()
    strong = lcm_utils._city_target_feedback({"city_target_feedback": {**feedback_world, "min_households": 0, "eps_min": 1}}, 2031)
    lcm_utils._CITY_FEEDBACK.clear()
    weak = lcm_utils._city_target_feedback({"city_target_feedback": {**feedback_world, "min_households": 0}}, 2031)
    assert strong[4] > weak[4] > 1
    assert strong[1] == weak[1]                         # A (950 households): eps = 9.5 either way


def test_feedback_once_per_year(feedback_world):
    cfg = {"city_target_feedback": feedback_world}
    first = lcm_utils._city_target_feedback(cfg, 2031)
    orca.add_table("households", pd.DataFrame({"building_id": [10] * 5000}))   # placements later in the year
    assert lcm_utils._city_target_feedback(cfg, 2031) is first


def test_feedback_without_previous_year_is_neutral(feedback_world, tmp_path):
    with pd.HDFStore(str(tmp_path / "run9999.h5"), "w"):
        pass
    m = lcm_utils._city_target_feedback({"city_target_feedback": feedback_world}, 2031)
    assert (m == 1.0).all()


def test_feedback_missing_target_year_stops(feedback_world):
    with pytest.raises(ValueError, match="t2032"):
        lcm_utils._city_target_feedback({"city_target_feedback": feedback_world}, 2032)
