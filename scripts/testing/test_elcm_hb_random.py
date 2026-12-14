"""lcm_utils.hb_random_place: sector-6 home-based jobs to random households (elcm.home_based_random),
and the NN home-based step skipping those sectors.

Run from the repository root:
    PYTHONPATH=. python scripts/testing/test_elcm_hb_random.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def hh(rows):
    """rows: (building_id, large_area_id, n households, sp_filter)."""
    r = [(b, la, f) for b, la, n, f in rows for _ in range(n)]
    return pd.DataFrame(r, columns=["building_id", "large_area_id", "sp_filter"])


def jobs(rows):
    """rows: (sector_id, home_based_status, building_id, large_area_id, n)."""
    r = [(s, hb, b, la) for s, hb, b, la, n in rows for _ in range(n)]
    return pd.DataFrame(r, columns=["sector_id", "home_based_status", "building_id", "large_area_id"])


def t_only_listed_unplaced_home_based():
    from lcm_utils import hb_random_place
    j = jobs([(6, 1, -1, 3, 5), (6, 0, -1, 3, 4), (6, 1, 7, 3, 3), (9, 1, -1, 3, 6)])
    out = hb_random_place(j, hh([(1, 3, 2, 0)]), [6], np.random.RandomState(0))
    assert out.index.tolist() == list(range(5)), out.index
    assert (out == 1).all()


def t_households_only_and_same_large_area():
    from lcm_utils import hb_random_place
    h = hh([(1, 3, 3, 0), (2, 3, 0, 0), (3, 3, 2, -1), (4, 5, 2, 0), (-1, 3, 5, 0)])
    j = jobs([(6, 1, -1, 3, 200), (6, 1, -1, 5, 50)])
    out = hb_random_place(j, h, [6], np.random.RandomState(1))
    assert set(out[j.large_area_id == 3]) == {1}, set(out[j.large_area_id == 3])
    assert set(out[j.large_area_id == 5]) == {4}


def t_split_follows_households():
    from lcm_utils import hb_random_place
    h = hh([(1, 3, 100, 0), (2, 3, 300, 0), (3, 3, 600, 0)])
    out = hb_random_place(jobs([(6, 1, -1, 3, 60000)]), h, [6], np.random.RandomState(2))
    sh = out.value_counts(normalize=True).sort_index().to_numpy()
    assert np.allclose(sh, [0.1, 0.3, 0.6], atol=0.01), sh


def t_no_households_or_no_sectors():
    from lcm_utils import hb_random_place
    j = jobs([(6, 1, -1, 99, 3)])
    assert len(hb_random_place(j, hh([(1, 3, 2, 0)]), [6])) == 0
    assert len(hb_random_place(j, hh([(1, 99, 2, 0)]), [])) == 0


def t_nn_step_skips_listed_sector():
    src = open(os.path.join(ROOT, "lcm_utils.py")).read()
    assert "if home_based and job_sector in hb_random_sectors:" in src
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "model_structure.yaml")))
    assert cfg["models"]["elcm"]["home_based_random"]["sectors"] == [6]


def main():
    tests = [t_only_listed_unplaced_home_based, t_households_only_and_same_large_area,
             t_split_follows_households, t_no_households_or_no_sectors, t_nn_step_skips_listed_sector]
    fails = 0
    for fn in tests:
        try:
            fn()
        except Exception as e:
            fails += 1
            print("  FAIL %s: %r" % (fn.__name__, e))
    print("%d of %d passed" % (len(tests) - fails, len(tests)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
