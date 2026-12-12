from pathlib import Path

import numpy as np

from scripts.experimental import tt1007_conditional_swing as C, tt1009_live_delay as L
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_swing_time_sampling_and_feedback_delay():
    # Per-example clipping must respect the end of each demonstration.
    x = np.arange(8.).reshape(2,4,1)
    t = np.array([[-1.,1.5,2.5],[0.,2.25,5.]])
    v = C.G.sample(x,t,np.array([2,4]))
    np.testing.assert_array_equal(v[:,:,0],[[0.,1.,1.],[4.,6.25,7.]])
    # Compare the historical slow phase transform with causal drive
    # interpolation at every time. Include saturation and a moving encoder.
    rng = np.random.default_rng(1009)
    q = rng.normal(size=(32,5))
    gain = np.column_stack((np.eye(5),np.zeros((5,10))))
    rates = rng.uniform(-.8,.8,(32,5))
    d = q+rates
    slow = L.D.transforms(d,q,11.,gain)[0]
    active = L.Delay()
    for j in range(32):
        u = np.r_[rates[j],.12]
        original = u.copy()
        result = active.step(u,q[j])
        np.testing.assert_array_equal(u,original)
        assert result[5]==u[5]
        np.testing.assert_allclose(result[:5],np.clip(slow[j]-q[j],-.8,.8),atol=1.e-13)


def test_practice_sources_and_awards():
    for module in (C.T,C.G,C,L.D):
        assert _read(module.ROOT/'summary.json')['protocol']==_hash(module.PLAN)
    sources = _read(C.T.ROOT/'summary.json')
    for name,h in sources['files'].items():
        assert _hash(C.T.ROOT/name)==h
    held = {pt['card']['id'] for f in _read(C.PLAN)['held'] for pt in _read(Path(f))['points']}
    with np.load(C.T.TRAIN) as f:
        assert not held.intersection(f['launch'])
        assert len(f['rows'])==sum(sources['examples'])
        assert np.isfinite(f['rows'][:,C.T.CUT]).all()
    with np.load(C.T.TEST) as f:
        assert f['public'].shape==(53,7,18)
    with np.load(C.T.FIXTURE) as f:
        paid = f['legal']
    assert paid.sum()==30
    for module in (C.G,C,L.D):
        s = _read(module.ROOT/'summary.json')
        assert s['paid']==paid.tolist()
        y = np.asarray(s['awards'])
        if module is L.D:
            assert np.sum(s['prior']==paid)==sources['agreement']==52
            for role,v in zip(s['roles'],y.transpose(1,0,2),strict=True):
                stats = C.G.summarize(v,paid)
                assert all(s['stats'][role][k]==q for k,q in stats.items())
            assert s['stats']['phase']['legal'][0]==35 and not s['advance']
        else:
            assert s['stats']==C.G.summarize(y,paid)
            assert not s['advance']


def test_live_delay_public_trigger_and_carry():
    p = _read(L.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    summary = _read(L.ROOT/'summary.json')
    scores = _read(L.ROOT/'delay.json')
    assert summary['protocol']==scores['protocol']==_hash(L.PLAN)
    assert summary['report']==_hash(L.ROOT/'delay.json')
    assert summary['stats']==scores['stats']
    obs = _read(L.H.ROOT/'observations.json.gz')
    tree = L.cKDTree([r['6'][:6] for r in obs['base']])
    state = p['start']
    count = 0
    for i,h in zip(p['indices'],scores['files'],strict=True):
        f = L.ROOT/f'delay-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        assert g['complete'] and g['start']==state
        assert g['returns']==scores['stats']['scores'][i]
        for pt in g['points']:
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                v = L.H.U.H.view(w['ticks'][6]['x'])
                expected = v is not None and tree.query(v/L.H.U.R.SCALE[:6],k=5)[0][-1]>p['cutoff']
                assert expected==bool(c['eligibility'].get('delayed'))
                count += int(expected)
        state = g['end']
    assert count==summary['delayed']
    assert summary['net']==sum(r['paid'][1]-r['paid'][0] for r in summary['changes'] if r['direct'])


def test_first_changes_are_the_same_rehearsed_arrivals():
    from scripts.experimental import tt1009_delay_audit as audit
    report = _read(L.ROOT/'rehearsal.json')
    assert report.pop('audit')==_hash(Path(audit.__file__))
    assert report.pop('source')==_hash(L.ROOT/'summary.json')
    assert report==audit.audit()
