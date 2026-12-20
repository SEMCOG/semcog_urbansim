"""utils city job rebalance: shifts by sector x home-based status, building type rules, capacity,
no move into empty buildings, tolerance, table inputs (DataFrame or orca) and the orca step.

Run: PYTHONPATH=. python scripts/testing/test_job_rebalance.py
"""
import ast
import os
import shutil
import sys
import tempfile
import types
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import utils  # noqa: E402

CITIES = np.array([11, 12, 13])


def world(types=((21, 22), (21, 22), (21, 22)), seed=0):
    """3 cities / units in large area 5. Per unit: 10 buildings of each type in `types`, 20 job
    spaces, 10 jobs of sector 1 or 2 each; 10 empty type-21 buildings; 10 houses (type 81) with
    4 households and 1 home-based job of sector 2."""
    rng = np.random.default_rng(seed)
    rows, jobs = [], []
    for u, ts in enumerate(types):
        for t in ts:
            for _ in range(10):
                rows.append((CITIES[u], t, 20, 0, 0))
                jobs += [(len(rows) - 1, int(rng.integers(1, 3)), 0) for _ in range(10)]
        for _ in range(10):
            rows.append((CITIES[u], 21, 20, 0, 0))  # empty: never receives
        for _ in range(10):
            rows.append((CITIES[u], 81, 0, 4, 0))
            jobs.append((len(rows) - 1, 2, 1))
    b = pd.DataFrame(rows, columns=['city_id', 'building_type_id', 'job_spaces', 'residential_units',
                                    'vacant_residential_units'])
    b['sp_filter'] = 0
    b['large_area_id'] = 5
    b.index = pd.Index(np.arange(len(b)) + 1000, name='building_id')
    j = pd.DataFrame(jobs, columns=['bpos', 'sector_id', 'home_based_status'])
    j['building_id'] = b.index.to_numpy()[j.bpos]
    j = j.drop(columns='bpos')
    j.index = pd.Index(np.arange(len(j)) + 1, name='job_id')
    return j, b


RF_EMPTY = pd.DataFrame(columns=['agents', 'location_expression', 'amount', 'year', 'action'])


def counts(j, b):
    c = j.building_id.map(b.city_id)
    return j.groupby([c, j.sector_id, j.home_based_status]).size()


def targets(j, b, add):
    """Target frame = current counts + add {(city, sector, hb): n}."""
    n = counts(j, b).astype(float)
    for k, v in add.items():
        n[k] = n.get(k, 0) + v
    t = n.rename('t2030').reset_index().rename(columns={'building_id': 'city_id'})
    t['t2025'] = t['t2035'] = t['t2030']
    t['unit_id'] = '5-' + t.city_id.astype(str)
    return t


def run(j, b, t, **kw):
    kw.setdefault('rng', np.random.default_rng(1))
    return utils.rebalance_city_jobs(j, b, 2030, t, **kw)


def t_shift_closes_gap_same_type():
    j, b = world()
    r = run(j, b, targets(j, b, {(11, 1, 0): -30, (13, 1, 0): 30}))
    lg = r['log']
    assert lg.loc[('5-11', 1, 0), 'shift_out'] == 30 and lg.loc[('5-13', 1, 0), 'shift_in'] == 30
    assert (lg.jobs_after == np.rint(lg.target)).all()
    m = r['moved']
    bt = b.building_type_id
    assert (bt[r['building_id'][m]].to_numpy() == bt[j.building_id[m]].to_numpy()).all()  # type kept
    assert lg.fallback_in.sum() == 0


def t_fallback_types_of_sector():
    """Unit 13 has no type 22: type-22 jobs go to the types where their sector is found."""
    j, b = world(types=((21, 22), (21, 22), (21,)))
    j = j[~((j.sector_id == 1) & (j.home_based_status == 0) & (j.building_id.map(b.building_type_id) == 21)
            & (j.building_id.map(b.city_id) == 11))]  # unit 11: sector 1 only in type 22
    r = run(j, b, targets(j, b, {(11, 1, 0): -20, (13, 1, 0): 20}))
    lg = r['log']
    assert lg.loc[('5-13', 1, 0), 'shift_in'] == 20 and lg.loc[('5-13', 1, 0), 'fallback_in'] == 20
    assert (b.building_type_id[r['building_id'][r['moved']]] == 21).all()


def t_capacity_and_no_empty_buildings():
    j, b = world()
    r = run(j, b, targets(j, b, {(11, 1, 0): -500, (13, 1, 0): 500}))
    nb = r['building_id']
    occ0 = j[j.home_based_status == 0].building_id.value_counts()
    occ1 = nb[j.home_based_status == 0].value_counts()
    got = occ1.reindex(b.index).fillna(0)
    assert (got <= np.maximum(b.job_spaces, occ0.reindex(b.index).fillna(0))).all()  # capacity
    assert (occ0.reindex(occ1.index).fillna(0) > 0).all()  # only buildings that had jobs
    # unit 13 has 20 buildings x 10 spaces of room: at most 200 in
    assert r['log'].loc[('5-13', 1, 0), 'shift_in'] <= 200


def t_home_based_capacity():
    j, b = world()
    r = run(j, b, targets(j, b, {(11, 2, 1): -8, (13, 2, 1): 8}))
    lg = r['log']
    assert lg.loc[('5-13', 2, 1), 'shift_in'] == 8
    nb = r['building_id'][j.home_based_status == 1]
    assert (nb.value_counts() <= 8).all()  # up to 2 per household of the house
    assert (b.building_type_id[r['building_id'][r['moved']]] == 81).all()
    # 1 household per house, holding its 1 home-based job: room only with 2 per household
    b1 = b.assign(residential_units=np.where(b.building_type_id == 81, 1, b.residential_units))
    t = targets(j, b1, {(11, 2, 1): -8, (13, 2, 1): 8})
    assert len(run(j, b1, t, hb_per_unit=1)['moved']) == 0
    r = run(j, b1, t)  # default 2
    assert r['log'].loc[('5-13', 2, 1), 'shift_in'] == 8
    assert (r['building_id'][j.home_based_status == 1].value_counts() <= 2).all()


def t_protected_btypes_open():
    """Jobs in protected types (sp_filter -1) move only when their type is in open_btypes; other
    sp_filter < 0 buildings (e.g. landmark worksites) stay closed."""
    j, b = world()
    p = (b.city_id == 11) & (b.building_type_id == 22)
    b.loc[p, ['building_type_id', 'sp_filter']] = [95, -1]  # protected type
    b.loc[(b.city_id == 11) & (b.building_type_id == 21), 'sp_filter'] = -1  # landmark, type 21
    t = targets(j, b, {(11, 1, 0): -10, (13, 1, 0): 10})
    assert len(run(j, b, t)['moved']) == 0  # all closed
    r = run(j, b, t, open_btypes=[95])
    assert len(r['moved']) == 10 and r['log'].loc[('5-11', 1, 0), 'shift_out'] == 10
    assert (b.building_type_id[j.building_id[r['moved']]] == 95).all()  # only from the open type


def t_closed_buildings():
    """closed_buildings (refiner job buildings): no job moves out or in, even for an open type."""
    j, b = world()
    p = (b.city_id == 11) & (b.building_type_id == 22)
    b.loc[p, ['building_type_id', 'sp_filter']] = [95, -1]  # protected type, opened below
    t = targets(j, b, {(11, 1, 0): -10, (13, 1, 0): 10})
    r = run(j, b, t, open_btypes=[95], closed_buildings=b.index[p].tolist())
    assert not b.loc[j.building_id[r['moved']], 'building_type_id'].eq(95).any()  # none from the closed ones
    assert not r['building_id'][r['moved']].isin(b.index[p]).any()  # none into them
    r = run(j, b, t, open_btypes=[95], closed_buildings=b.index[b.city_id == 11].tolist())
    assert len(r['moved']) == 0  # whole source city closed: nothing moves


def t_step_refiner_buildings_closed():
    """the orca step closes the buildings named in refiner job records (switch on by default)."""
    j, b = world()
    t = targets(j, b, {(11, 1, 0): -10, (13, 1, 0): 10})
    n = counts(j, b).groupby(level=[1, 2]).sum()
    ct = pd.DataFrame({'large_area_id': 5, 'total_number_of_jobs': n.to_numpy()},
                      index=pd.MultiIndex.from_tuples([(2030,) + k for k in n.index],
                                                      names=['year', 'sector_id', 'home_based_status']))
    src = b.index[b.city_id == 11]
    rf = pd.DataFrame({'agents': 'jobs', 'location_expression': [f'building_id=={i}' for i in src],
                       'amount': 1, 'year': 2027, 'action': 'Add'})
    cfg = {'large_areas': [5], 'tolerance': 5, 'check_tolerance': 0.001}
    out, _, _ = _step(j, b, t, ct, cfg, rf=rf)
    assert (out.building_id == j.building_id).all()  # city 11 closed: no job moved
    out, _, _ = _step(j, b, t, ct, dict(cfg, keep_refiner_job_buildings=False), rf=rf)
    assert (out.building_id != j.building_id).sum() == 10  # switch off: the 10 jobs move


def t_tolerance_5_jobs():
    j, b = world()
    r = run(j, b, targets(j, b, {(11, 1, 0): -5, (13, 1, 0): 5}))
    assert len(r['moved']) == 0
    r = run(j, b, targets(j, b, {(11, 1, 0): -6, (13, 1, 0): 6}))
    assert len(r['moved']) == 6
    # a lone unit off: closed with units inside the band
    r = run(j, b, targets(j, b, {(11, 1, 0): -8, (12, 1, 0): 4, (13, 1, 0): 4}))
    assert len(r['moved']) == 8


def t_controls_and_table_inputs():
    """Controls scale off groups; DataFrames, no large_area_id and orca tables agree."""
    import orca
    j, b = world(seed=2)
    t = targets(j, b, {(11, 1, 0): -30, (13, 1, 0): 30})
    c = counts(j, b).groupby(level=[1, 2]).sum()
    c = pd.Series(c.to_numpy(), index=pd.MultiIndex.from_tuples([(5,) + k for k in c.index]))
    c[(5, 2, 0)] *= 1.1  # off 10%: scaled
    r1 = run(j, b, t, controls=c)
    ch = r1['check']
    assert ch.scaled.tolist() == [False, True, False] and len(r1['warnings']) == 1
    r = utils.rebalance_city_jobs(j, b, 2031, t, controls=c, rng=np.random.default_rng(1))
    assert len(r['check']) == 0 and r['warnings'] == []  # filled year: no check
    r2 = run(j, b.drop(columns='large_area_id'), t, controls=c)
    tmp = tempfile.mkdtemp()
    try:
        t.to_csv(os.path.join(tmp, 't.csv'), index=False)
        r3 = run(orca.DataFrameWrapper('jobs', j), orca.DataFrameWrapper('buildings', b),
                 os.path.join(tmp, 't.csv'), controls=c)
    finally:
        shutil.rmtree(tmp)
    for r in (r2, r3):
        assert r['building_id'].equals(r1['building_id']) and r['log'].equals(r1['log'])
    assert (j.building_id == world(seed=2)[0].building_id).all()  # input not changed
    assert len(r1['moved']) == 30


def two_la_world():
    """world() twice: cities 11-13 in large area 5, cities 21-23 in large area 6."""
    j5, b5 = world(seed=5)
    j6, b6 = world(seed=6)
    b6 = b6.assign(city_id=b6.city_id + 10, large_area_id=6)
    b6.index = b6.index + 10000
    j6 = j6.assign(building_id=j6.building_id + 10000)
    j6.index = j6.index + 100000
    return pd.concat([j5, j6]), pd.concat([b5, b6])


def _step(j, b, tgt, ct, cfg, rf=None):
    """Run models.job_rebalance_step (orca) on these tables; returns (jobs after, output dir files)."""
    import orca
    mod = ast.parse(open(os.path.join(ROOT, 'models.py')).read())
    mod.body = [n for n in mod.body if isinstance(n, ast.FunctionDef)
                and n.name in ('_city_job_dir', '_rebalance_log', '_left_off', 'job_rebalance_step')]
    tmp = tempfile.mkdtemp()
    try:
        orca.add_table('jobs', j.copy())
        orca.add_table('buildings', b)
        orca.add_table('annual_employment_control_totals', ct)
        orca.add_table('refiner_events', RF_EMPTY if rf is None else rf)
        orca.add_injectable('year', lambda iter_var: iter_var)
        orca.add_injectable('data_out_dir', tmp)
        orca.add_injectable('random_seed', 1)
        orca.add_injectable('city_job_targets_path', os.path.join(tmp, 't.csv'))
        orca.add_injectable('city_job_targets', tgt)
        ns = {'orca': orca, 'np': np, 'pd': pd, 'os': os, 'shutil': shutil, 'time': time, 'utils': utils,
              'assumptions': types.SimpleNamespace(PROTECTED_BTYPES={95: 'Parking Garage'}),
              'model_configs': {'elcm': {'city_job_rebalance': cfg}}}
        exec(compile(mod, 'models.py', 'exec'), ns)
        orca.run(['job_rebalance'], iter_vars=[2030])
        d = os.path.join(tmp, 'city_job_rebalance')
        return (orca.get_table('jobs').to_frame(['building_id', 'sector_id', 'home_based_status']),
                pd.read_csv(os.path.join(d, 'target_check.csv')), pd.read_csv(os.path.join(d, '2030.csv')))
    finally:
        shutil.rmtree(tmp)


def t_only_selected_large_areas():
    """Both large areas off target (and large area 6 off its control); only the selected large
    area 5 is checked and rebalanced. Large area 6: no move, no check, no warning, no log row."""
    j, b = two_la_world()
    t = targets(j, b, {(11, 1, 0): -30, (13, 1, 0): 30, (21, 1, 0): -40, (23, 1, 0): 40})
    t['unit_id'] = t.unit_id.where(t.city_id < 20, '6-' + t.city_id.astype(str))
    n = counts(j, b)
    la = n.index.get_level_values(0).map(lambda c: 5 if c < 20 else 6)
    c = n.groupby([la, n.index.get_level_values(1), n.index.get_level_values(2)]).sum().astype(float)
    c[(6, 2, 0)] *= 1.2  # large area 6 off its control: would be scaled and warned if checked
    la6 = b.index[b.large_area_id == 6]

    # function: selected large area only
    r = run(j, b, t, controls=c, large_areas=[5])
    m = r['moved']
    assert len(m) == 30
    assert (b.large_area_id[j.building_id[m]] == 5).all() and (b.large_area_id[r['building_id'][m]] == 5).all()
    k6 = j.building_id.isin(la6)
    assert r['building_id'][k6].equals(j.building_id[k6])  # large area 6 jobs untouched
    assert set(r['check'].large_area_id) == {5} and r['warnings'] == []
    assert set(r['log'].large_area_id) == {5}
    # both selected: large area 6 moves too (and is checked, scaled, warned)
    r = run(j, b, t, controls=c, large_areas=[5, 6])
    assert set(b.large_area_id[j.building_id[r['moved']]]) == {5, 6} and len(r['warnings']) == 1

    # orca step with the setting
    ct = pd.DataFrame({'large_area_id': c.index.get_level_values(0), 'total_number_of_jobs': c.to_numpy()},
                      index=pd.MultiIndex.from_arrays([[2030] * len(c), c.index.get_level_values(1),
                                                       c.index.get_level_values(2)],
                                                      names=['year', 'sector_id', 'home_based_status']))
    out, chk, log = _step(j, b, t, ct, {'large_areas': [5], 'tolerance': 5, 'check_tolerance': 0.001})
    ch = out.building_id != j.building_id
    assert ch.sum() == 30 and not (ch & k6).any()
    assert set(chk.large_area_id) == {5} and set(log.large_area_id) == {5}


def t_review_layout_and_large_areas():
    """Review layout (no city_id; name + la; outside-home / all) gives the same moves as the
    standard layout; large areas not listed are left alone."""
    j, b = world(seed=4)
    t = targets(j, b, {(11, 1, 0): -30, (13, 1, 0): 30})
    cities = pd.DataFrame({'large_area_id': 5, 'city_name': ['Alpha (Wayne)', 'Beta', 'Gamma']},
                          index=pd.Index(CITIES, name='city_id'))
    names = {'5-11': 'Alpha', '5-12': 'Beta', '5-13': 'Gamma'}
    rv = []
    for (u, sec), g in t.groupby(['unit_id', 'sector_id']):
        for y in (2025, 2030, 2035):
            nh = g[g.home_based_status == 0]['t%d' % y].sum()
            rv.append((u, 5, names[u], y, 'sector_%02d' % sec, g['t%d' % y].sum(), nh))
    rv = pd.DataFrame(rv, columns=['unit_id', 'la', 'name', 'year', 'sector', 'jobs_target',
                                   'jobs_target_outside_home'])
    rv = pd.concat([rv, rv.groupby(['unit_id', 'la', 'name', 'year'], as_index=False)[
        ['jobs_target', 'jobs_target_outside_home']].sum().assign(sector='all')])
    w = utils.city_job_targets_from_review(rv, cities)
    assert set(w.city_id) == set(CITIES)
    r1 = run(j, b, t)
    r2 = run(j, b, rv, cities=cities)
    assert r2['building_id'].equals(r1['building_id']) and len(r1['moved']) == 30
    r3 = run(j, b, rv, cities=cities, large_areas=[5])
    assert r3['building_id'].equals(r1['building_id'])
    r4 = run(j, b, t, large_areas=[7])  # large area 5 not listed: no check, no move
    assert len(r4['moved']) == 0 and len(r4['log']) == 0


def t_orca_step():
    import orca
    src = open(os.path.join(ROOT, 'models.py')).read()
    keep = {'_city_job_dir', '_rebalance_log', '_left_off', 'job_rebalance_step'}
    mod = ast.parse(src)
    mod.body = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    assert len(mod.body) == 4
    tmp = tempfile.mkdtemp()
    try:
        j, b = world(seed=3)
        targets(j, b, {(11, 1, 0): -20, (12, 1, 0): 20}).to_csv(os.path.join(tmp, 't.csv'), index=False)
        n = counts(j, b).groupby(level=[1, 2]).sum()
        ct = pd.DataFrame({'large_area_id': 5, 'total_number_of_jobs': n.to_numpy()},
                          index=pd.MultiIndex.from_tuples([(2030,) + k for k in n.index],
                                                          names=['year', 'sector_id', 'home_based_status']))
        orca.add_table('jobs', j.copy())
        orca.add_table('buildings', b)
        orca.add_table('annual_employment_control_totals', ct)
        orca.add_table('refiner_events', RF_EMPTY)
        orca.add_injectable('year', lambda iter_var: iter_var)
        orca.add_injectable('data_out_dir', tmp)
        orca.add_injectable('random_seed', 1)
        orca.add_injectable('city_job_targets_path', os.path.join(tmp, 't.csv'))
        orca.add_injectable('city_job_targets', utils.read_city_targets(os.path.join(tmp, 't.csv')))
        os.remove(os.path.join(tmp, 't.csv'))  # in memory only: the step must not read files
        ns = {'orca': orca, 'np': np, 'pd': pd, 'os': os, 'shutil': shutil, 'time': time, 'utils': utils,
              'assumptions': types.SimpleNamespace(PROTECTED_BTYPES={95: 'Parking Garage'}),
              'model_configs': {'elcm': {'city_job_rebalance': {
                  'large_areas': [5], 'tolerance': 5, 'check_tolerance': 0.001}}}}
        exec(compile(mod, 'models.py', 'exec'), ns)
        orca.run(['job_rebalance'], iter_vars=[2030])
        d = os.path.join(tmp, 'city_job_rebalance')
        assert sorted(os.listdir(d)) == ['2030.csv', 't.csv', 'target_check.csv']
        txt = open(os.path.join(tmp, 'diagnostics', 'target_rebalance_log.log')).read()
        print(txt)
        assert '2030 job_rebalance' in txt and 'large_areas [5]' in txt and 'scaled to the control' in txt
        assert 'left off target, city / sector / home-based (beyond 5 jobs): 0' in txt
        out = orca.get_table('jobs').to_frame(['building_id', 'sector_id', 'home_based_status'])
        c = counts(out, b)
        assert c[(11, 1, 0)] == counts(j, b)[(11, 1, 0)] - 20  # moved out
        assert c.sum() == len(j)
        assert not pd.read_csv(os.path.join(d, 'target_check.csv')).scaled.any()
    finally:
        shutil.rmtree(tmp)


def main():
    tests = [t_shift_closes_gap_same_type, t_fallback_types_of_sector, t_capacity_and_no_empty_buildings,
             t_home_based_capacity, t_protected_btypes_open, t_closed_buildings, t_step_refiner_buildings_closed, t_tolerance_5_jobs, t_controls_and_table_inputs,
             t_review_layout_and_large_areas, t_only_selected_large_areas, t_orca_step]
    fails = 0
    for t in tests:
        try:
            t()
            print('PASS', t.__name__)
        except Exception as e:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print('FAIL', t.__name__, e)
    print('%d of %d passed' % (len(tests) - fails, len(tests)))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
