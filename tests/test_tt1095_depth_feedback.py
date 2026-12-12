from pathlib import Path
import numpy as np

from scripts.experimental import tt1098_depth_audit as A
from scripts.experimental.tt4_transfer_trial import _read,_hash

R,S,T = A.R,A.S,A.T


def verified(m):
    z = _read(m.ROOT/'summary.json')
    assert _hash(m.PLAN)==z['protocol']
    assert all(_hash(Path(f))==h for f,h in _read(m.PLAN)['pins'].items())
    return z


def test_depth_map():
    for t in [.2,.31,.45]:
        def point(y,v):
            desired = T.target_y(-.994,y-.994,v,t)
            return desired+.994,(desired+.994-y)/t
        op = np.array([point(1.,0.),point(0.,1.)]).T
        np.testing.assert_allclose(np.poly(op),[1.,-1.,.25],atol=1.e-13)


def test_diagnostic_and_pilot():
    diagnostic = verified(T)
    rows = diagnostic['rows']
    assert len(rows)==22
    assert len([r for r in rows if not r['capped']])==3
    pilot = verified(S)
    assert pilot['advance']
    for r in pilot['rows']:
        path = S.ROOT/r['file']
        assert _hash(path)==r['digest']
        assert r['score']==_read(path)['trial']['score']


def test_historical_pairs():
    z = verified(R)
    assert z['survival']==dict(base=5,damped=6) and z['spoiled']==0
    for c,r in zip(_read(R.PLAN)['cases'],z['rows'],strict=True):
        original = Path(c['origin'])
        path = R.ROOT/original.name
        audit = R.ROOT/('audit-'+path.name)
        assert r['trial']==_hash(path) and r['audit']==_hash(audit)
        a,d,receipt = _read(original),_read(path),_read(audit)
        assert a['trial']['seed']==d['trial']['seed']==c['seed']
        assert a['before']==d['before'] and not d['before']['trials']
        assert receipt['digest']==r['trial'] and receipt['blade_gripper_m']>0
        assert len(receipt['verified'])==r['damped']['score']
        assert len(d['history'])==R.CAP and d['censored']


def test_equal_exposure():
    p = verified(A)
    proof = A.ROOT/'pilot-audits.json.gz'
    assert p['proofs']==_hash(proof)
    for record in _read(proof):
        assert _hash(Path(record['file']))==record['digest']
        assert record['score']==len(record['verified'])
    arm = T.M.T.A.Arm()
    for pair in p['rows']:
        for role,f in zip(['base','damped'],pair['paths'],strict=True):
            assert A.metrics(_read(Path(f)),pair['n'],arm)==pair[role]
