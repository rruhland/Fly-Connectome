from pathlib import Path
import numpy as np
from scripts.experimental import tt1450_wing_lessons as U, tt1453_motion_prior as A
from scripts.experimental import tt1454_practice_value as V, tt1452_sweep_audit as W
from scripts.experimental.tt4_transfer_trial import _read,_hash


def summary(m):
    s = _read(m.ROOT/'summary.json')
    assert s['protocol']==_hash(m.PLAN)
    return s


def test_rails_and_distinct_shots():
    a,b = [U.actions(side) for side in ('left','right')]
    np.testing.assert_array_equal(a,b*[-1,1,1,1,-1])
    assert len(np.unique(a,axis=0))==31
    s = summary(U)
    assert not s['passed'] and U.stats(s['rows'])==s['stats']['all']
    assert len({r['prefix'] for r in s['rows']})==67
    for i,r in enumerate(s['rows']):
        f = U.ROOT/f'case-{i:02}.json.gz'
        assert r['digest']==_hash(f) and r['legal']==_read(f)['legal']
        assert r['paid']==r['legal'][0]


def test_paired_games_and_credit():
    s = _read(W.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    runs = []
    p = _read(W.PLAN)
    assert p['indices']==list(range(8))
    for role in ['prior','fixed']:
        v = s[role]
        rpt = W.ROOT/f'{role}.json'
        assert v['report']==_hash(rpt) and _read(rpt)['protocol']==_hash(W.PLAN)
        witness = W.ROOT/'replay'/f'{role}.json'
        assert v['replay']==_hash(witness)
        games = []
        state = p['start']
        for i,h in enumerate(_read(rpt)['files']):
            f = W.ROOT/f'{role}-{i:02}.json.gz'
            assert h==_hash(f)
            g = _read(f)
            assert g['start']==state and g['complete'] and g['points'][-1]['reason']=='arm_fault'
            state = g['end']
            games.append(g)
        assert [g['returns'] for g in games]==v['scores']
        assert W.T.L.metrics.summarize(W.T.L.metrics.records(games))==v['switches']
        assert sum(len(pt['actions']) for g in games for pt in g['points'])==v['commands']
        runs.append(games)
    assert W.compare(*runs)==s['visits']
    assert [s[r]['stats']['total'] for r in ['prior','fixed']]==[15,13]


def test_trajectory_credit_and_source_separation():
    s,v = summary(A),summary(V)
    assert A.stats(s['rows'])==s['stats'] and V.score(v['rows'])==v['stats']
    assert s['stats']['union']==25 and not s['stats']['passed'] and not v['stats']['passed']
    with np.load(V.BANK) as data:
        bank = dict(data)
    center = _read(A.PLAN)['center']
    np.testing.assert_allclose(A.fold(A.fold(bank['path'],-1,center),-1,center),bank['path'],atol=1e-15)
    assert not set(bank['ids']) & {r['launch'] for r in s['rows']}
    cases = {r['prefix']:i for i,r in enumerate(summary(U)['rows'])}
    for i,(r,b) in enumerate(zip(s['rows'],v['rows'],strict=True)):
        j = cases[r['prefix']]
        t = _read(U.ROOT/f'case-{j:02}.json.gz')['earlier']
        idx = V.choose(bank,t,center,i)
        np.testing.assert_array_equal(idx,b['idx'])
        assert bank['legal'][idx[0]].all() and not bank['legal'][idx[2]].any()
        assert all(len(set(bank['ids'][ids]))==V.N for ids in idx)
        assert r['prefix']==b['prefix'] and r['legal'][2]==b['legal'][0][0]


def test_teacher_solutions_are_native_and_outside_both_earlier_banks():
    from scripts.experimental import tt1471_new_recoveries as B
    old = _read(B.G.ROOT/'summary.json')['rows']
    out = {}
    for g,r in zip(old,summary(A)['rows'],strict=True):
        assert g['prefix']==r['prefix']
        if not (g['prior'] or g['lesson_legal'] or g['sweep_legal']) and any(r['legal']):
            out[r['prefix']] = (r['legal'].index(True),g['exit'][1])
    rows = summary(B)['rows']
    assert len(out)==len(rows)==4
    for i,r in enumerate(rows):
        f = B.ROOT/f'case-{i:02}.json.gz'
        v = _read(f)
        assert r['digest']==_hash(f) and v['protocol']==_hash(B.PLAN)
        assert not v['base']['legal'] and v['branch']['replay']['legal'] and r['legal']
        assert B.R.digest_json(v['branch']['tape'])==v['branch']['replay']['commands']
        j,y = out.pop(r['prefix'])
        assert r['action']==j and r['geometry']['exit'][1]>y
    assert not out
