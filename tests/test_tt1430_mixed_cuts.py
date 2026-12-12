from pathlib import Path
import numpy as np

from scripts.experimental import tt1430_mixed_cuts as D, tt1431_base_momentum as B
from scripts.experimental import tt1432_long_cut as L, tt1433_actuator_response as A
from scripts.experimental import tt1434_force_review as F, tt1438_effort_probe as E
from scripts.experimental import tt1439_high_witness as H
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_phases_and_scores():
    plan = _read(D.PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    old = _read(D.ROOT/'summary.json')
    assert old['protocol']==_hash(D.PLAN) and old['fixture']==_hash(D.DATA)
    with np.load(D.DATA) as data:
        assert len(data['state'])==len(data['received'])==246
    assert len({r['prefix'] for r in old['rows']})==len(old['rows'])==82
    new = _read(L.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in new['pins'].items())
    assert len(old['errors'])==3 and all(o==-6 for i,o in old['errors'])
    assert sum(r['paid'] for r in old['rows'])==46
    for r,z in zip(old['rows'],new['rows'],strict=True):
        assert r['prefix']==z['prefix']
        assert r['paid']==z['paid']
        assert (z['error'] or 0)<1.e-7
        if z['before']!=z['paid']:
            assert 32<z['touch']<=L.LENGTH
        for v in r['checks'][1:]:
            assert v['paid']==r['paid'] and v['hit']==r['touched']
            assert (v['error'] or 0)<1.e-7


def test_signed_timing_and_effort():
    for mod in (B,A,E):
        assert all(_hash(Path(f))==h for f,h in _read(mod.PLAN)['pins'].items())
        assert _read(mod.ROOT/'summary.json')['protocol']==_hash(mod.PLAN)
    y = _read(B.ROOT/'summary.json')
    assert y['stats']['both']==B.stats(y['rows'])
    assert not y['passed']
    delta = B.shift([-.3,-.7,.9,0.,-5.,0.],[-.3,-1.,.8,0.,-4.5,1.])
    assert np.allclose(delta[1],-delta[2]) and not delta[1].sum()
    assert np.sum(abs(delta[1]))==1.2
    z = _read(A.ROOT/'summary.json')
    runner = _read(A.ROOT/'runner.json')
    assert runner['checker']==_hash(Path(F.__file__))
    assert runner['summary']==_hash(A.ROOT/'summary.json')
    assert len(z['rows'])==74
    for r in z['rows']:
        assert all(0<=v<=1 for v in r['saturation'])
    faults = [r for r in z['rows'] if r['family']!='other' and not r['paid']]
    assert A.stats(faults)==z['stats']['wing_fault']
    assert sum(r['velocity']==0. for r in faults)==15


def test_equal_spans_and_disjoint_experience():
    p,s = _read(E.PLAN),_read(E.ROOT/'summary.json')
    assert s['passed'] and E.stats(s['rows'])==s['stats']
    assert not set(p['launches'])&{r['launch'] for r in s['rows']}
    w = dict(ticks=[dict(q=[.15]*6,ref=[.35]*6)]*9)
    tape = np.full((32,5),.7)
    d = E.commands(w,tape,np.full(6,.08),np.array(p['fit']))
    assert abs(d).max()<=.8
    np.testing.assert_array_equal(d[0],tape)
    diff = d[2::2]-d[1::2]
    span = np.zeros_like(diff)
    for i in range(20):
        span[i,2,i%5] = 2*E.AMPLITUDE[i//5]
    np.testing.assert_allclose(diff,span)


def test_high_games_reissued():
    root = H.H.ROOT
    table = _read(root/'changes.json')
    assert table['summary']==_hash(root/'summary.json')
    assert table['checker']==_hash(Path(H.__file__))
    for label,s in _read(root/'summary.json')['panels'].items():
        folder = root/label
        assert all(_hash(Path(f))==h for f,h in _read(folder/'protocol.json')['pins'].items())
        assert s['summary']==_hash(folder/'fixed.json')
        assert s['replay']==_hash(folder/'replay/fixed.json')
        entries = iter(_read(folder/'replay/fixed.json')['points'])
        state = _read(folder/'protocol.json')['start']
        for i,h in enumerate(_read(folder/'fixed.json')['files']):
            f = folder/f'fixed-{i:02}.json.gz'
            assert _hash(f)==h
            g = _read(f)
            assert g['start']==state and g['points'][-1]['reason']=='arm_fault'
            state = g['end']
            for pt in g['points']:
                entry = next(entries)
                assert entry['events']==H.W.W.digest_json(pt['events'])
                assert entry['placements']==H.W.W.digest_json(pt['placements'])
            assert entry['count']['closing']==s['high']['scores'][i]
        assert next(entries,None) is None
