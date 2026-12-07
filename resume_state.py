"""Run state kept in the run h5, so a resumed run continues it instead of starting it again.

checkpoint_targets.py keeps the base-year targets. This module keeps two states that the run
builds in memory and updates year by year (group /resume_state):
  - taz_trend/y<year>: models.update_taz_hlcm_trend TAZ totals of the base year and of every
    simulated year (a resume needs the years up to 10 back for the TAZ change variables);
  - city_excess_momentum: models.city_excess_momentum (excess per city, first year).
A run writes them when they are made; a resume reads them back
(assumptions.update_store_from_checkpoint) and saves them in its own h5 again.
"""
import os

import orca
import pandas as pd

GROUP = "resume_state"


def _run_h5():
    return orca.get_injectable("run_h5") if orca.is_injectable("run_h5") else None


def save(name, value):
    """Write value (DataFrame or Series) to /resume_state/<name> in this run's h5."""
    path = _run_h5()
    if path is None:
        return
    with pd.HDFStore(path, "a") as st:
        st["%s/%s" % (GROUP, name)] = value


def read(store):
    """Dict name -> value of /resume_state in store ({} for a run written before it)."""
    prefix = "/%s/" % GROUP
    return {k[len(prefix):]: store[k] for k in store.keys() if k.startswith(prefix)}


def saved():
    """The state read from the checkpoint ({} when not resumed)."""
    return (orca.get_injectable("checkpoint_resume_state")
            if orca.is_injectable("checkpoint_resume_state") else {})


def taz_trend_years():
    """{year (str): TAZ totals} read from the checkpoint."""
    return {k.split("/")[1][1:]: v for k, v in saved().items() if k.startswith("taz_trend/")}


def save_taz_trend(year, df):
    save("taz_trend/y%s" % year, df)


def save_momentum(state):
    origin, excess = state
    save("city_excess_momentum", pd.DataFrame({"excess": excess, "origin": int(origin)}))


def momentum():
    """(origin, excess) from the checkpoint, or None."""
    df = saved().get("city_excess_momentum")
    if df is None:
        return None
    return int(df["origin"].iloc[0]), df["excess"]


def stop_file_path():
    """<run h5 without .h5>.STOP: create this file to stop the run before its next year."""
    return _run_h5()[:-3] + ".STOP"


def check_stop(year):
    """Message when the stop file exists (the file is removed, so a resume runs on), else None.

    The years before are complete in the run h5 (orca writes each year when it ends)."""
    path = stop_file_path()
    if not os.path.exists(path):
        return None
    os.remove(path)
    return "Stop file %s found: run stopped before %d; resume from %d" % (path, year, year - 1)
