from types import SimpleNamespace
import numpy as np
from scripts.continual import impulse_roll as s


def test_normal_and_tangent_for_either_face():
    n = np.array([[0.,0.,0.,0.,0.,1.]])
    jac = np.zeros((6,5))
    jac[3,4] = 1.
    arm = SimpleNamespace(pose=lambda q:n,tangent=lambda q:jac)
    for a in (-.16,0.,.08,.32):
        for sign in (-1,1):
            jump = sign*np.array([np.sin(a),.01,np.cos(a)])
            np.testing.assert_allclose(s.angle(arm,None,jump),np.clip(a,-.24,.24),atol=1.e-12)


def test_missing_and_late_evidence():
    assert s.estimate(None,None,None,None,[[None,None,None]]*32+[[None,None,[0,0,1]]]) is None


def test_first_reversal():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert r['transfer'] and r['replace']
    for g,rows in r['groups'].items():
        assert r['summary'][g]['sign']==len(rows)
        assert all(z['impact']['last']<32 for z in rows)
