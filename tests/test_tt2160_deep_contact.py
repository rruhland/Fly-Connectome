from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2162_face_teacher as T, tt2164_contact_native as V
from scripts.experimental import tt2170_supported_rise as S, tt2181_wrist_gravity as G
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)

I,C,B = V.I,V.I.C,V.I.B


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_prestep_contact():
    check(_read(C.PLAN))
    s = _read(B.ROOT/'summary.json')
    check(s)
    assert B.report()==s
    g = list(s['groups'].values())
    assert sum(t['selected']['all']['legal'] for t in g)==38
    assert sum(t['selected']['rim']['legal'] for t in g)==31
    assert sum(t['selected']['face']['legal'] for t in g)==7
    d = C.load()
    f = B.features(d['approach'],d['motion'])
    assert np.all(sum(f[k].astype(int) for k in ('face','rim','miss','back'))==1)


def test_matched_face_practice():
    check(_read(T.PLAN))
    s = _read(T.ROOT/'summary.json')
    check(s)
    assert T.report()==s and not s['passed']
    assert [t['face'] for t in s['groups'].values()]==[5,2,0]


def test_no_held_training():
    check(_read(I.PLAN))
    s = _read(I.ROOT/'summary.json')
    check(s)
    assert I.report()==s and not s['passed'] and not s['feedback']
    d = C.load()
    fits = I.models(d)
    for key in d:
        if d[key].dtype==np.float64:
            d[key][31:] = np.nan
        else:
            d[key][31:] = 0
    for a,b in zip(fits,I.models(d),strict=True):
        for x,y in zip(a,b,strict=True):
            np.testing.assert_array_equal(x,y)


def test_reissued_held_commands():
    s = _read(V.ROOT/'summary.json')
    check(s)
    fits = I.models(C.load())
    optics = I.R.B.Z.E.bank()[2]
    with np.load(I.K.G.LIMITS) as f:
        limits = f['limits']
    held = [r for r in _read(I.R.B.C.ROOT/'3/summary.json')['rows']
            if I.R.B.C.alert(_read(Path(r['f']))['points'][r['point']]['windows'][r['leg']])]
    held.extend(r for r in _read(I.R.B.Z.ROOT/'summary.json')['rows']
                if I.R.B.C.alert(_read(Path(r['f']))['points'][r['point']]['windows'][r['leg']]))
    assert len(held)==18
    with np.load(I.ROOT/'effects.npz') as f:
        for i,r in enumerate(held,31):
            t = _read(Path(r['f']))['points'][r['point']]['windows'][r['leg']]['ticks'][0]
            u = V.infer(t,limits,optics,fits)
            np.testing.assert_allclose(u,f['moves'][i],atol=1.e-10)
            assert abs(u).max()<=.8
        rows = s['rows']
        assert len(rows)==14 and len({r['prefix'] for r in rows})==7
        assert [[r['i']-31,r['option']] for r in rows]==np.argwhere(f['legal'][31:]).tolist()
        for row in rows:
            assert row['prefix']==held[row['i']-31]['prefix']
            assert row['award']['kind']=='legal_return' and row['award']['side']==1
            assert row['exit_error']<1.e-7
            np.testing.assert_allclose(row['rates'],f['moves'][row['i'],row['option']],atol=1.e-10)


def test_supported_rise():
    check(_read(S.ROOT/'online/protocol.json'))
    s = _read(S.ROOT/'summary.json')
    check(s)
    with patch.object(S.A,'R',S):
        assert S.A.report()==s
    assert s['total']['qualified']==128 and not s['total']['reachable']
    assert s['summary']['answered']==s['summary']['stats']['total']==21
    assert s['bounce']['deep']==[1,9] and not s['passed']


def test_motor_predictions():
    check(_read(G.H.PLAN))
    s = _read(G.H.ROOT/'summary.json')
    assert s==G.H.report() and not s['passed'] and s['prior']
    assert s['stats']['all']['4']['late']['n']==43


def test_wrist_gravity():
    check(_read(G.PLAN))
    s = _read(G.ROOT/'summary.json')
    check(s)
    assert s==G.report() and s['passed']
    assert [r['count'] for r in s['rows']]==[13,14,13,13]
    assert all(r['ticks']==270 and r['reason'] is None for r in s['rows'])
    assert all(r['error']<.12 for r in s['rows'])


def test_gravity_transfer():
    from scripts.experimental import tt2184_first_apex as apex
    for mod in (apex.X,apex.B):
        check(_read(mod.PLAN))
        s = _read(mod.ROOT/'summary.json')
        check(s)
        assert mod.report()==s
    switch = _read(apex.X.ROOT/'summary.json')
    assert switch['retained'] and switch['passed']
    assert not switch['benefit'] and not switch['gravity'] and not s['passed']
    runs = switch['runs']
    assert [runs[k]['ten'] for k in apex.E.ROLES]==[3,2,3]
    assert sum(r['table_ticks'] for r in runs['carry']['rows'])==1081
    assert runs['reset']['rows'][-1]['count']==0
    assert runs['reset']['rows'][-1]['all_awards']==14
    data = _read(apex.ROOT/'summary.json')
    check(data)
    for role in apex.ROLES:
        subset = [r for r in data['rows'] if r['role']==role]
        assert len(subset)==4
        for i,r in enumerate(subset):
            path = (apex.B if role=='cold' else apex.X).ROOT/f"{r['key']}-{role}.json.gz"
            p = _read(path)['trial']
            assert p['seed']==apex.X.JOBS[i][0]
            award = next((e for e in p['events'] if e['kind']=='bounce' and e['index']==1),None)
            assert bool(award)==r['awarded']
            if award:
                assert abs(award['rise']*1000-r['rise_mm'])<1.e-7
        assert abs(np.mean([abs(r['rise_mm']-120.) for r in subset])-data['stats'][role]['mae'])<1.e-9
