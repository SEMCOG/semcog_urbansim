"""utils city HH + HH pop rebalance: target interpolation, target check, shifts and swaps, and the
orca step hh_pop_rebalance of models.py on synthetic tables.

Run from the repository root:
    PYTHONPATH=. python scripts/testing/test_hh_pop_rebalance.py
"""
import ast
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import utils  # noqa: E402


def t_interpolation_hits_5_year_points():
    df = pd.DataFrame({'t2025': [100, 10], 't2030': [150, 10], 't2035': [140, 20]}, index=['a', 'b'])
    y = utils.targets_yearly(df)
    assert list(y.columns) == list(range(2025, 2036))
    assert y.loc['a', 2030] == 150 and y.loc['b', 2035] == 20
    assert y.loc['a', 2027] == 120 and abs(y.loc['b', 2033] - 16) < 1e-9


def t_check_passes_and_scales():
    ula = pd.Series([1, 1, 2], index=['a', 'b', 'c'])
    th = pd.Series([60.0, 40.0, 50.0], index=ula.index)
    tp = pd.Series([150.0, 100.0, 100.0], index=ula.index)
    c_hh = pd.Series({1: 100.0, 2: 50.0})
    c_pop = pd.Series({1: 250.1, 2: 110.0})
    h, p, rows = utils.check_city_pop_targets(th, tp, ula, c_hh, c_pop, 0.001)
    assert (h == th).all() and not rows[rows.kind == 'hh'].scaled.any()
    assert p['a'] == 150 and p['b'] == 100  # LA 1 within 0.1%: as is
    assert abs(p['c'] - 110) < 1e-9  # LA 2 off 10%: scaled
    r = rows[(rows.kind == 'hh_pop') & (rows.large_area_id == 2)].iloc[0]
    assert r.scaled and abs(r.gap + 1 / 11) < 1e-9


def world(n_per_unit=(400, 400, 400), seed=0):
    """3 units in one LA, 2 classes; 10 households per building, 12 units each."""
    rng = np.random.default_rng(seed)
    nb = sum(n_per_unit) // 10
    bu = np.repeat(np.arange(3), np.array(n_per_unit) // 10)
    bc = np.tile([0, 1], nb // 2 + 1)[:nb].astype(np.int8)
    bres = np.full(nb, 12)
    hb = np.repeat(np.arange(nb), 10)
    hp = rng.integers(1, 6, len(hb))
    hs = rng.integers(0, 6, len(hb))
    return hb, hp, hs, np.ones(len(hb), bool), bu, bc, bres, np.ones(nb, bool), np.zeros(3, int)


def t_swaps_close_pop_gap_keep_hh():
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world()
    hu = bu[hb]
    H = np.bincount(hu).astype(float)
    P = np.bincount(hu, weights=hp)
    tp = P + np.array([-60, 20, 40])
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, H, tp, tol=0.0, rng=np.random.default_rng(1))
    assert (log.hh_after == H).all() and log.shift_out.sum() == 0
    assert (log.pop_after == tp).all(), log
    ch = nb != hb
    assert (bc[nb[ch]] == bc[hb[ch]]).all()  # housing class kept
    # every unit keeps its segment mix (swaps pair the same segment)
    for u in range(3):
        a = np.bincount(hs[bu[hb] == u], minlength=6)
        b = np.bincount(hs[bu[nb] == u], minlength=6)
        assert (a == b).all()
    assert (np.bincount(nb, minlength=len(bu)) == np.bincount(hb, minlength=len(bu))).all()


def t_shift_into_vacant_only():
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world()
    H = np.bincount(bu[hb]).astype(float)
    P = np.bincount(bu[hb], weights=hp)
    th = H + np.array([-30, 0, 30])
    bok[bu == 2] = np.arange((bu == 2).sum()) % 2 == 0  # half the receiving buildings closed
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, th, P, tol=0.0, rng=np.random.default_rng(2))
    assert log.shift_out[0] == 30 and log.shift_in[2] == 30  # full HH gap
    occ0, occ = np.bincount(hb, minlength=len(bu)), np.bincount(nb, minlength=len(bu))
    gain = np.flatnonzero(occ > occ0)  # buildings that received shifted households
    assert len(gain) and bok[gain].all() and (bu[gain] == 2).all()
    assert (occ <= bres).all()
    assert (log.hh_after == th).all()
    assert log.hh_after.sum() == H.sum() and log.pop_after.sum() == P.sum()


def t_tolerance_full_gap():
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world()
    H = np.bincount(bu[hb]).astype(float)
    P = np.bincount(bu[hb], weights=hp)
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, H, P + [-10, 0, 10],
                            tol=10, rng=np.random.default_rng(3))
    assert (nb == hb).all()  # gap inside the band (10 persons)
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, H, P + [-11, 0, 11],
                            tol=10, rng=np.random.default_rng(3))
    assert (log.pop_after - log.pop_before).tolist() == [-11, 0, 11]  # beyond it: the full gap
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, H, P + [-16, 8, 8],
                            tol=10, rng=np.random.default_rng(3))
    assert (log.pop_after - log.pop_before).tolist() == [-16, 8, 8]  # lone unit off: closed via units inside the band
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, H, P + [-50, 0, 50],
                            tol=0.0, rng=np.random.default_rng(3))
    assert (log.pop_after - log.pop_before).tolist() == [-50, 0, 50]  # full gap in one year


def t_class_rules():
    """Mobile homes: no moves in or out. Swaps SF-SF / MF-MF. Shifts: SF to SF or MF, MF to MF only."""
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world((600, 600, 600))
    bc = np.array([0, 1, -1] * (len(bu) // 3 + 1))[:len(bu)].astype(np.int8)
    H = np.bincount(bu[hb]).astype(float)
    P = np.bincount(bu[hb], weights=hp)
    for th, tp in ((H + [-40, 0, 40], P), (H, P + [-80, 20, 60])):
        nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, th, tp,
                                         tol=0.0, rng=np.random.default_rng(5))
        ch = np.flatnonzero(nb != hb)
        assert len(ch) > 0
        c0, c1 = bc[hb[ch]], bc[nb[ch]]
        assert (c0 >= 0).all() and (c1 >= 0).all()  # no mobile home moves
        assert not ((c0 == 1) & (c1 == 0)).any()  # MF never to SF
        if log.shift_out.sum() == 0:
            assert (c0 == c1).all()  # swaps keep the class
    assert ((c0 == 0) & (c1 == 0)).any() and ((c0 == 1) & (c1 == 1)).any()


def t_fewest_moves():
    """Households already moved are swap partners first; largest size difference first."""
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world((600, 600, 600), seed=6)
    H = np.bincount(bu[hb]).astype(float)
    P = np.bincount(bu[hb], weights=hp)
    th, tp = H + [-30, 0, 30], P + [0, 150, -150]  # shift 0 -> 2, then pop 2 -> 1
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, th, tp,
                                     tol=0.0, rng=np.random.default_rng(6))
    moved = int((nb != hb).sum())
    n_sw = int(log.swaps.sum()) // 2
    assert log.shift_out.sum() == 30 and n_sw > 0
    assert moved < log.shift_out.sum() + 2 * n_sw  # some shifted households also swapped
    assert ((bu[hb] == 0) & (bu[nb] == 1)).sum() >= 20  # most shifted (0 -> 2) reused in swaps (2 -> 1)
    assert (log.pop_after == np.rint(log.target_pop)).all()
    assert n_sw < 150  # more than one person per swap on average


def t_pop_first():
    """No same-segment pair across units: the pop gap is closed by pop shifts, HH gives way."""
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world()
    hs = bu[hb].copy()  # one segment per unit: no swap possible
    H = np.bincount(bu[hb]).astype(float)
    P = np.bincount(bu[hb], weights=hp)
    tp = P + [-60, 0, 60]
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, H, tp,
                                     tol=10, rng=np.random.default_rng(7))
    assert log.swaps.sum() == 0 and log.pop_shift_out[0] > 0 and log.pop_shift_in[2] > 0
    assert (np.abs(log.pop_after - tp) <= 10).all()  # pop within the band
    assert (log.hh_after != H).any()  # HH match given up
    assert (np.bincount(nb, minlength=len(bu)) <= np.maximum(bres, np.bincount(hb, minlength=len(bu)))).all()
    ch = nb != hb
    assert not ((bc[hb[ch]] == 1) & (bc[nb[ch]] == 0)).any()  # MF never to SF
    assert log.pop_shift_out[0] <= 60 // 5 + 2  # largest households first


def t_unmovable_and_other_la_untouched():
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world()
    ula = np.array([1, 1, 2])
    hok[bu[hb] == 0] = False
    H = np.bincount(bu[hb]).astype(float)
    P = np.bincount(bu[hb], weights=hp)
    nb, log = utils.hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, H, P + [-50, 0, 50],
                            tol=0.0, rng=np.random.default_rng(4))
    assert (nb == hb).all()  # unit 0 unmovable, unit 2 alone in its LA


def t_tables_dataframe_or_orca():
    """utils.rebalance_city_households: plain DataFrames (targets as frames or files, no
    controls, no large_area_id column) give the same result as orca tables."""
    import orca
    hb, hp, hs, hok, bu, bc, bres, bok, ula = world((600, 400, 300), seed=4)
    bid = np.arange(len(bu)) + 1000
    cities = np.array([11, 12, 13])
    bld = pd.DataFrame({'city_id': cities[bu], 'large_area_id': 5, 'residential_units': bres,
                        'building_type_id': np.where(bc == 0, 81, 83), 'hu_filter': 0,
                        'sp_filter': 0}, index=pd.Index(bid, name='building_id'))
    hh = pd.DataFrame({'building_id': bid[hb], 'persons': hp, 'income_tercile': hs // 2 + 1,
                       'with_seniors': hs % 2, 'sp_filter': 0},
                      index=pd.Index(np.arange(len(hb)) + 1, name='household_id'))
    H = hh.building_id.map(bld.city_id).value_counts().reindex(cities).to_numpy()
    P = hh.groupby(hh.building_id.map(bld.city_id)).persons.sum().reindex(cities).to_numpy()
    tgt = lambda v: pd.DataFrame({'city_id': cities, 'unit_id': ['5-11', '5-12', '5-13'],
                                  't2025': v, 't2035': v})
    th, tp = tgt(H + [-20, 5, 15]), tgt(P + [-70, 30, 40])
    run = lambda h, b, a, c: utils.rebalance_city_households(
        h, b, 2030, a, c, pop_tol=10, rng=np.random.default_rng(9))
    r1 = run(hh, bld, th, tp)  # DataFrames
    r2 = run(hh, bld.drop(columns='large_area_id'), th, tp)  # LA from the unit_id prefix
    tmp = tempfile.mkdtemp()
    try:
        th.to_csv(os.path.join(tmp, 'h.csv'), index=False)
        tp.to_csv(os.path.join(tmp, 'p.csv'), index=False)
        r3 = run(orca.DataFrameWrapper('households', hh), orca.DataFrameWrapper('buildings', bld),
                 os.path.join(tmp, 'h.csv'), os.path.join(tmp, 'p.csv'))  # orca tables, files
    finally:
        shutil.rmtree(tmp)
    for r in (r2, r3):
        assert r['building_id'].equals(r1['building_id']) and r['log'].equals(r1['log'])
    assert len(r1['check']) == 0 and r1['warnings'] == []  # no controls: no check
    assert (hh.building_id.to_numpy() == bid[hb]).all()  # inputs not changed
    m = r1['moved']
    assert len(m) and (r1['building_id'].loc[m] != hh.building_id.loc[m]).all()
    assert (r1['building_id'].drop(m) == hh.building_id.drop(m)).all()
    occ = r1['building_id'].value_counts().sub(hh.building_id.value_counts(), fill_value=0)
    assert occ[occ != 0].sort_index().astype(int).equals(r1['occupied'].sort_index())
    lg = r1['log']
    assert (lg.hh_after == np.rint(lg.target_hh)).all() and ((lg.pop_after - lg.target_pop).abs() <= 10).all()
    assert r1['summary'].startswith('[hh_pop_rebalance] 2030:')
    # int32 building_id (run h5): same result, dtype kept
    r4 = run(hh.astype({'building_id': np.int32}), bld, th, tp)
    assert r4['building_id'].dtype == np.int32 and r4['building_id'].astype(np.int64).equals(r1['building_id'])
    # controls: no check in a filled year (2030, between t2025 / t2035), checked in a given year
    c = pd.Series([1.0], index=[5])
    r5 = utils.rebalance_city_households(hh, bld, 2030, th, tp, c_hh=c, c_pop=c, pop_tol=10,
                                         rng=np.random.default_rng(9))
    assert len(r5['check']) == 0 and r5['warnings'] == [] and r5['log'].equals(r1['log'])
    r6 = utils.rebalance_city_households(hh, bld, 2035, th, tp, c_hh=c, c_pop=c, pop_tol=10,
                                         rng=np.random.default_rng(9))
    assert len(r6['check']) == 2 and len(r6['warnings']) == 2


def t_orca_steps():
    """The orca step of models.py on synthetic tables."""
    import orca
    src = open(os.path.join(ROOT, 'models.py')).read()
    keep = {'_city_pop_cfg', '_city_pop_dir', '_rebalance_log', '_left_off', 'hh_pop_rebalance_step'}
    mod = ast.parse(src)
    mod.body = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    assert len(mod.body) == 5
    tmp = tempfile.mkdtemp()
    try:
        hb, hp, hs, hok, bu, bc, bres, bok, ula = world((600, 400, 300))
        bid = np.arange(len(bu)) + 1000
        cities = np.array([11, 12, 13])
        bld = pd.DataFrame({'city_id': cities[bu], 'large_area_id': 5, 'residential_units': bres,
                            'building_type_id': np.where(bc == 0, 81, 83), 'hu_filter': 0,
                            'sp_filter': 0}, index=pd.Index(bid, name='building_id'))
        hh = pd.DataFrame({'building_id': bid[hb], 'persons': hp, 'income_tercile': hs // 2 + 1,
                           'with_seniors': hs % 2, 'sp_filter': 0},
                          index=pd.Index(np.arange(len(hb)) + 1, name='household_id'))
        H = hh.building_id.map(bld.city_id).value_counts().reindex(cities)
        P = hh.groupby(hh.building_id.map(bld.city_id)).persons.sum().reindex(cities)
        tgt = lambda v: pd.DataFrame({'city_id': cities, 'unit_id': ['5-11', '5-12', '5-13'],
                                      't2025': v, 't2030': v})
        tgt(H.to_numpy()).to_csv(os.path.join(tmp, 'hh.csv'), index=False)
        tp = P.to_numpy() + np.array([-40, 10, 30])
        tgt(tp).to_csv(os.path.join(tmp, 'pop.csv'), index=False)
        orca.add_table('households', hh.copy())
        orca.add_table('buildings', bld)
        orca.add_table('annual_household_control_totals', pd.DataFrame(
            {'large_area_id': [5], 'total_number_of_households': [len(hh)]},
            index=pd.Index([2030], name='year')))
        remi = pd.DataFrame({'2030': [P.sum() * 1.05]}, index=pd.Index([5], name='large_area_id'))
        orca.add_injectable('year', lambda iter_var: iter_var)
        orca.add_injectable('data_out_dir', tmp)
        orca.add_injectable('random_seed', 1)
        orca.add_injectable('city_hh_targets_path', os.path.join(tmp, 'hh.csv'))
        orca.add_injectable('city_hh_pop_targets_path', os.path.join(tmp, 'pop.csv'))
        orca.add_injectable('city_hh_targets', pd.read_csv(os.path.join(tmp, 'hh.csv')))
        orca.add_injectable('city_hh_pop_targets', pd.read_csv(os.path.join(tmp, 'pop.csv')))
        os.remove(os.path.join(tmp, 'hh.csv'))  # in memory only: the step must not read files
        os.remove(os.path.join(tmp, 'pop.csv'))
        ns = {'orca': orca, 'np': np, 'pd': pd, 'os': os, 'shutil': shutil, 'time': time,
              'utils': utils, '_resolve_hh_pop_target': lambda: orca.DataFrameWrapper('r', remi),
              'model_configs': {'hlcm': {'calibration': {'city_pop_rebalance': {
                  'pop_tolerance': 0, 'check_tolerance': 0.001}}}}}
        exec(compile(mod, 'models.py', 'exec'), ns)
        orca.run(['hh_pop_rebalance'], iter_vars=[2030])
        d = os.path.join(tmp, 'city_pop_rebalance')
        chk = pd.read_csv(os.path.join(d, 'target_check.csv'))
        assert chk[chk.kind == 'hh_pop'].scaled.all() and not chk[chk.kind == 'hh'].scaled.any()
        assert sorted(os.listdir(d)) == ['2030.csv', 'hh.csv', 'pop.csv', 'target_check.csv']
        txt = open(os.path.join(tmp, 'diagnostics', 'target_rebalance_log.log')).read()
        print(txt)
        assert '2030 hh_pop_rebalance' in txt and 'WARNING 2030 large area 5 hh_pop' in txt
        assert 'result: [hh_pop_rebalance] 2030:' in txt and 'detail: city_pop_rebalance/2030.csv' in txt
        out = orca.get_table('households').to_frame(['building_id', 'persons'])
        c = out.building_id.map(bld.city_id)
        assert (c.value_counts().reindex(cities) == H).all()  # HH by unit unchanged
        assert out.persons.sum() == P.sum()
        got = out.groupby(c).persons.sum().reindex(cities).to_numpy()
        want = tp * P.sum() / tp.sum()  # scaled to the placed total
        assert np.abs(got - want).max() <= 1, (got, want)
        assert (out.building_id != hh.building_id).sum() > 0
    finally:
        shutil.rmtree(tmp)


def main():
    tests = [t_interpolation_hits_5_year_points, t_check_passes_and_scales,
             t_swaps_close_pop_gap_keep_hh, t_shift_into_vacant_only,
             t_tolerance_full_gap, t_class_rules, t_fewest_moves, t_pop_first, t_tables_dataframe_or_orca,
             t_unmovable_and_other_la_untouched, t_orca_steps]
    fails = 0
    for fn in tests:
        try:
            fn()
        except Exception as e:
            fails += 1
            import traceback
            traceback.print_exc()
            print("  FAIL %s: %r" % (fn.__name__, e))
    print("%d of %d passed" % (len(tests) - fails, len(tests)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
