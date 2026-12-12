"""Audit training provenance, direct response reproducibility and ablations."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1000_velocity_practice as B, tt1001_exit_reflex as T
from scripts.experimental.tt4_transfer_trial import _hash, _read


def verified(source):
    plan = _read(source.PLAN)
    s = _read(source.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f,h in plan['pins'].items())
    rows, index = B.read(source.PLAN, source.path)
    assert all(s[k] == v for k,v in index.items())
    return plan,s,rows


def test_calibration():
    p,s,rows = verified(B)
    assert s['eligible'] == s['agree'] == len(rows) == 109 and s['advance']
    assert sum(not r['paid'] and any(r['legal'][1:]) for r in rows) == s['capacity'] == 13
    for r in rows:
        assert r['paid'] == r['legal'][0]
        assert len(r['legal']) == 11
        np.testing.assert_array_equal(r['coeff'],B.probes(None)[0])
        assert np.max(abs(np.array(r['packet']['basis']))) <= .45 + 1e-12
    b,c = T.fit(rows)
    with np.load(T.MODEL) as model:
        np.testing.assert_allclose(b,model['bias'],atol=1e-12)
        np.testing.assert_allclose(c,model['response'],atol=1e-12)


def test_direct_transfer():
    p,s,rows = verified(T)
    def ids(plan):
        return {pt['card']['id'] for f in plan['games'] for pt in _read(Path(f))['points']}
    assert ids(p).isdisjoint(ids(_read(B.PLAN)))
    with np.load(T.MODEL) as trained:
        decide = T.proposals((trained['bias'],trained['response']))
    for r in rows:
        # The direct decision is reproduced with the anticipated physics and
        # calibrated basis alone. No actual contact or award available here.
        inputs = {k:r['packet'][k] for k in ('x','z','rel','effect','basis')}
        actions,note = decide(inputs)
        np.testing.assert_allclose(actions,r['coeff'],atol=1e-12)
        assert note[0]['change'] == r['note'][0]['change']
        np.testing.assert_allclose(actions[1],-actions[3])
        edit = np.einsum('ij,jkl->ikl',actions,inputs['basis'])
        assert np.max(abs(edit)) <= .64 + 1e-12
    paid = np.array([r['paid'] for r in rows],bool)
    first = np.array([r['opening'] for r in rows])
    y = np.array([r['legal'] for r in rows],bool)
    stats = s['stats']
    assert len(rows) == stats['eligible']
    assert int((y[:,0]==paid).sum()) == stats['agreement']
    assert y.sum(0).tolist() == stats['wins']
    assert (y & ~paid[:,None]).sum(0).tolist() == stats['saves']
    assert (~y & paid[:,None]).sum(0).tolist() == stats['losses']
    assert (~y & (paid & first)[:,None]).sum(0).tolist() == stats['first']


def test_native_reissue():
    from scripts.experimental import tt1002_native_exit as native
    plan = _read(native.PLAN)
    run = _read(native.ROOT/'context.json')
    report = _read(native.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    assert _hash(Path(native.__file__).with_name('tt1002_context.py')) == run['runner']
    assert report['protocol'] == _hash(native.PLAN) == run['protocol']
    records = []
    for i,h in enumerate(report['files']):
        assert _hash(native.path(i))==h
        data = _read(native.path(i))
        assert data['protocol']==report['protocol']
        records.extend(data['rows'])
    assert [[v[k] for k in ('game','j','k')] for v in records]==plan['todo']
    assert len(records)==report['stats']['n']==33
    observed = []
    for r in records:
        for v in r['result']:
            assert v['replayed'] and len(v['events'])==64
            tape = np.array(v['tape'])
            assert tape.shape[1]==6 and len(tape)<=10
            assert not np.any(tape[:,-1]) and np.max(abs(tape))<=.8000001
        observed.append([v['legal'] for v in r['result']])
    assert sum(y==r['isolated'] for r,y in zip(records,observed,strict=True))==report['stats']['agree']
    assert sum(b and not a for a,b in observed)==report['stats']['saved']
    assert sum(a and not b for a,b in observed)==report['stats']['lost']


def test_early_authority():
    from scripts.experimental import tt1003_early_authority as early
    plan = _read(early.PLAN)
    report = _read(early.ROOT/'summary.json')
    assert report['protocol']==_hash(early.PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    unsolved = [dict(i=r['game'],j=r['j'],k=r['k']) for r in B.read()[0] if not any(r['legal'])]
    assert plan['cases']==unsolved and len(unsolved)==7
    labels = []
    for c,h in zip(unsolved,report['files'],strict=True):
        f = early.ROOT/f"case-{c['i']:02}.json.gz"
        z = _read(f)
        assert _hash(f)==h and z['case']==c and z['protocol']==report['protocol']
        labels.append(z['legal'])
        d = np.array(z['drives']).reshape(2,11,14,5)
        np.testing.assert_allclose(d[:,1:6]+d[:,6:],2*np.repeat(d[:,:1],5,axis=1),atol=1e-12)
        assert np.max(abs(d-d[:,:1]))<=.45+1e-12
    y = np.array(labels)
    assert report['capacity']==y.any(2).sum(0).tolist()
    assert report['references']==y[:,:,0].sum(0).tolist()
    assert report['advance']==(not y[:,0,0].any() and report['capacity'][1]>=3)
