"""lcm_utils.hb_slots: home-based ELCM candidates are occupied units only.

Run from the repository root:
    PYTHONPATH=. python scripts/testing/test_elcm_hb_slots.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def bld(rows):
    """rows: (building_id, residential_units, vacant_residential_units)."""
    return pd.DataFrame(rows, columns=["bid", "residential_units", "vacant_residential_units"]).set_index("bid")


def t_empty_homes_get_no_slots():
    from lcm_utils import hb_slots
    b = bld([(1, 1, 1), (2, 1, 0), (3, 10, 4), (4, 10, 10)])
    assert hb_slots(b).tolist() == [0, 1, 6, 0], hb_slots(b)


def t_overfull_and_nan_are_safe():
    from lcm_utils import hb_slots
    b = bld([(1, 2, -1), (2, np.nan, 0), (3, 3, np.nan)])
    assert hb_slots(b).tolist() == [3, 0, 0], hb_slots(b)


def t_filter_drops_vacant_buildings():
    b = bld([(1, 1, 1), (2, 1, 0), (3, 0, 0), (4, 5, 2)])
    q = b.query("(residential_units>0)&(vacant_residential_units<residential_units)")
    assert q.index.tolist() == [2, 4], q.index


def main():
    tests = [t_empty_homes_get_no_slots, t_overfull_and_nan_are_safe, t_filter_drops_vacant_buildings]
    fails = 0
    for fn in tests:
        try:
            fn()
        except AssertionError as e:
            fails += 1
            print("  FAIL %s: %s" % (fn.__name__, e))
    print("%d of %d passed" % (len(tests) - fails, len(tests)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
