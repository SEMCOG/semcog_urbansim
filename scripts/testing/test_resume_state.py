"""Unit tests for the stop file and the resume state (resume_state.py).

Run from the repo root: PYTHONPATH=. python -m pytest scripts/testing/test_resume_state.py -q
"""
import os

import orca
import pandas as pd
import pytest

import resume_state


# ---- resume state and stop file ---------------------------------------------------------
@pytest.fixture
def run_h5(tmp_path):
    path = str(tmp_path / "run9999.h5")
    orca.add_injectable("run_h5", path)
    yield path
    for k in ("run_h5", "checkpoint_resume_state"):
        orca.orca._INJECTABLES.pop(k, None)


def test_resume_state_round_trip(run_h5):
    taz = pd.DataFrame({"hh_count": [10, 20]}, index=pd.Index([1, 2], name="zone_id"))
    resume_state.save_taz_trend(2025, taz)
    resume_state.save_taz_trend(2026, taz + 1)
    resume_state.save_momentum((2025, pd.Series([1.5, -2.0], index=[1005, 1010])))
    with pd.HDFStore(run_h5, "r") as st:
        state = resume_state.read(st)
    orca.add_injectable("checkpoint_resume_state", state)
    years = resume_state.taz_trend_years()
    assert sorted(years) == ["2025", "2026"]
    pd.testing.assert_frame_equal(years["2026"], taz + 1)
    origin, excess = resume_state.momentum()
    assert origin == 2025
    assert excess.to_dict() == {1005: 1.5, 1010: -2.0}


def test_no_state_when_not_resumed(run_h5):
    assert resume_state.taz_trend_years() == {}
    assert resume_state.momentum() is None


def test_stop_file(run_h5):
    stop = run_h5[:-3] + ".STOP"
    assert resume_state.stop_file_path() == stop
    assert resume_state.check_stop(2031) is None  # no file: runs on
    open(stop, "w").close()
    assert "stopped before 2031; resume from 2030" in resume_state.check_stop(2031)
    assert not os.path.exists(stop)  # removed, so the resume runs on
