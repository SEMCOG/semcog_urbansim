"""Unit tests for the HH pop calibration options:
HLCM size match, city-factor fade, make_city_factors --recent-weight / --guard-csv.

Run from the repo root: PYTHONPATH=. python -m pytest scripts/testing/test_hh_pop_calibration.py -q
"""
import os
import subprocess
import sys

import numpy as np
import orca
import pandas as pd
import pytest

from lcm_utils import SIZE_CLASSES, _city_factor_fade_exponent, _hlcm_size_match, size_class

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---- size match -------------------------------------------------------------------------
@pytest.fixture
def size_base():
    # tract 1: many 5+ households, tract 2: few; large area 3 shares 0.25 each class
    ratios = pd.DataFrame({
        "tract_size_ratio_1": [0.10, 0.40], "tract_size_ratio_2": [0.20, 0.30],
        "tract_size_ratio_3_4": [0.20, 0.25], "tract_size_ratio_5p": [0.50, 0.05],
        "tract_hh_total": [1000, 1000]}, index=pd.Index([1, 2], name="tract_id"))
    orca.add_table("tract_hh_type_base_ratios", ratios)
    orca.add_injectable("hlcm_la_segment_base_shares", pd.Series(
        {(3, "tract_size_ratio_%s" % c): 0.25 for c in SIZE_CLASSES}))
    yield
    orca.orca._TABLES.pop("tract_hh_type_base_ratios", None)
    orca.orca._INJECTABLES.pop("hlcm_la_segment_base_shares", None)


def test_size_class():
    assert list(size_class([1, 2, 3, 4, 5, 9])) == ["1", "2", "3_4", "3_4", "5p", "5p"]


def test_size_match_off():
    assert _hlcm_size_match(None, np.array([1, 5]), np.array([1, 2]), 3, 0) is None
    assert _hlcm_size_match({"enabled": False}, np.array([1, 5]), np.array([1, 2]), 3, 0) is None


def test_size_match_is_a_permutation(size_base):
    rng = np.random.default_rng(1)
    persons = rng.integers(1, 7, 400)
    tracts = np.repeat([1, 2], 200)
    out = _hlcm_size_match({"enabled": True}, persons, tracts, 3, 7)
    assert sorted(out) == list(range(400))  # every slot once: tract counts unchanged


def test_size_match_sends_large_households_to_their_tracts(size_base):
    rng = np.random.default_rng(2)
    persons = rng.integers(1, 7, 2000)
    tracts = np.repeat([1, 2], 1000)
    out = _hlcm_size_match({"enabled": True, "beta": 1.0}, persons, tracts, 3, 3)
    got = tracts[out]
    big = size_class(persons) == "5p"
    one = size_class(persons) == "1"
    assert (got[big] == 1).mean() > 0.6  # tract 1 is the 5+ tract (ratio 2 vs 0.2 -> clip 0.5)
    assert (got[one] == 2).mean() > 0.55
    # same seed, same result
    np.testing.assert_array_equal(out, _hlcm_size_match({"enabled": True}, persons, tracts, 3, 3))


def test_size_match_needs_base_shares(size_base):
    with pytest.raises(ValueError):
        _hlcm_size_match({"enabled": True}, np.array([1, 5]), np.array([1, 2]), 99, 0)
    with pytest.raises(ValueError):
        _hlcm_size_match({"enabled": True, "beta": 0}, np.array([1]), np.array([1]), 3, 0)


# ---- city-factor fade -------------------------------------------------------------------
def test_fade_exponent():
    assert _city_factor_fade_exponent(None, 2040) == 1.0
    assert _city_factor_fade_exponent({"start_year": 2030, "years": 0}, 2040) == 1.0
    cfg = {"start_year": 2030, "years": 15}
    assert _city_factor_fade_exponent(cfg, 2028) == 1.0
    assert _city_factor_fade_exponent(cfg, 2030) == 1.0
    assert _city_factor_fade_exponent(cfg, 2045) == pytest.approx(np.exp(-1))
    assert 0.4 ** _city_factor_fade_exponent(cfg, 2055) == pytest.approx(0.4 ** np.exp(-25 / 15))
    with pytest.raises(ValueError):
        _city_factor_fade_exponent({"start_year": 2030, "years": -1}, 2040)


# ---- make_city_factors options ----------------------------------------------------------
H2020 = pd.read_csv(os.path.join(REPO, "configs", "households_by_city_2020.csv"),
                    index_col="city_id").households
CITIES = [1005, 1010, 1015]  # Wayne (large area 3)
GROWTH = {1005: 1.10, 1010: 1.02, 1015: 0.97}  # 2020 -> 2025: the second grows, below the area


def _fake_run(path):
    """Three Wayne cities, 2025-2027; 2% of the first city's households move to the second."""
    bld = pd.DataFrame({"city_id": CITIES}, index=pd.Index([10, 20, 30], name="building_id"))
    n = {c: int(round(H2020[c] * GROWTH[c])) for c in CITIES}
    with pd.HDFStore(path, "w") as st:
        st["base/buildings"] = bld
        hh = pd.DataFrame({"building_id": np.repeat([10, 20, 30], [n[c] for c in CITIES]),
                           "large_area_id": 3})
        st["base/households"] = hh
        for y in (2026, 2027):
            st["%d/buildings" % y] = bld
            h = hh.copy()
            h.loc[h.index[: n[1005] // 50], "building_id"] = 20
            st["%d/households" % y] = h


def _factors(tmp_path, extra, name):
    run = str(tmp_path / "run.h5")
    _fake_run(run)
    out = str(tmp_path / ("%s.csv" % name))
    cmd = [sys.executable, os.path.join(REPO, "scripts", "estimation", "make_city_factors.py"),
           "--runs", run, "--first-year", "2026", "--last-year", "2027", "--hlcm-model", "m",
           "--out", out, "--shrink-k", "0", "--cap-pct", "0"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=REPO))
    assert r.returncode == 0, r.stderr
    return pd.read_csv(out, index_col="city_id"), r.stdout


def _guard(tmp_path, growth):
    path = tmp_path / "guard.csv"
    pd.DataFrame({"city_id": CITIES, "growth": growth}).to_csv(path, index=False)
    return str(path)


def test_guard_without_growth_cities_changes_nothing(tmp_path):
    base, _ = _factors(tmp_path, [], "base")
    g, out = _factors(tmp_path, ["--guard-csv", _guard(tmp_path, [-1.0, -1.0, -1.0])], "g")
    pd.testing.assert_series_equal(base.factor, g.factor)
    assert "0 cities grew" in out


def test_guard_lifts_a_growing_city(tmp_path):
    base, _ = _factors(tmp_path, [], "base")
    g, out = _factors(tmp_path, ["--guard-csv", _guard(tmp_path, [0.5, 0.5, 0.5]),
                                 "--guard-floor", "0.05"], "g")
    assert "2 cities grew" in out and "1 lifted" in out  # 1015 shrank, so it has no guard
    assert g.target_net[1010] > base.target_net[1010]
    assert g.target_net[1015] == pytest.approx(base.target_net[1015])


def test_recent_weight(tmp_path):
    trend = tmp_path / "hh2010.csv"
    pd.DataFrame({"city_id": CITIES, "households": [int(H2020[c] * 0.9) for c in CITIES]}).to_csv(trend, index=False)
    t, _ = _factors(tmp_path, ["--trend-csv", str(trend), "--trend-year", "2010"], "t")
    w0, _ = _factors(tmp_path, ["--trend-csv", str(trend), "--trend-year", "2010",
                                "--recent-weight", "0"], "w0")
    w1, _ = _factors(tmp_path, ["--trend-csv", str(trend), "--trend-year", "2010",
                                "--recent-weight", "1"], "w1")
    b, _ = _factors(tmp_path, [], "b")
    pd.testing.assert_series_equal(t.target_net, w0.target_net)  # weight 0 = the trend alone
    pd.testing.assert_series_equal(b.target_net, w1.target_net)  # weight 1 = 2020-25 alone


def test_recent_weight_needs_trend(tmp_path):
    run = str(tmp_path / "run.h5")
    _fake_run(run)
    cmd = [sys.executable, os.path.join(REPO, "scripts", "estimation", "make_city_factors.py"),
           "--runs", run, "--first-year", "2026", "--last-year", "2027", "--hlcm-model", "m",
           "--out", str(tmp_path / "x.csv"), "--recent-weight", "0.5"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=REPO))
    assert r.returncode != 0 and "--recent-weight needs --trend-csv" in r.stderr

