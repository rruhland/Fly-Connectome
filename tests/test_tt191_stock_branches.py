import numpy as np

from scripts.experimental.tt191_patch_continuation import geometry, values
from scripts.experimental.tt191_stock_branches import NOMINAL_NO_LOAD, constraints, kind


def test_stock_polytope_matches_both_signed_force_envelopes_and_reference_limits():
    M=np.diag([.3,.18,.21,.15,.16]); bias=np.array([.05,-.06,0.,.30,-.10]); damp=np.eye(5)*.09
    q=np.zeros(5); ql=-np.ones(5)*4;qh=-ql; cap=np.ones(5)*3.35
    kp=np.full(5,221.);kv=np.full(5,7.);h=.140
    A,b,box=constraints(M,bias,damp,q,ql,qh,kp,kv,-cap,cap,h)
    rng=np.random.default_rng(1191)
    for v in rng.uniform(-4.16,4.16,(50,5)):
        tau=(M/h+damp)@v+bias
        maximum=cap*np.clip(1-v/NOMINAL_NO_LOAD,0.,1.)
        minimum=-cap*np.clip(1+v/NOMINAL_NO_LOAD,0.,1.)
        expected=bool(np.all((minimum<=tau)&(tau<=maximum)))
        assert bool(np.all(A@v<=b))==expected
        assert all(a<=x<=z for x,(a,z) in zip(v,box,strict=True))


def test_tangent_paddle_translation_must_compensate_offset_velocity():
    end=np.r_[[0.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,.4,0.]]
    patch=np.array([.072,.006,0.]);old=geometry(end,patch,1.)
    move=end.copy();move[0]=.007;move[10]+=.007
    other=geometry(move,patch,1.);d=values(other,old,np.array([1.,0.,0.]),np.array([0.,1.,0.]))
    assert d['inward_m']==.007 and d['axial_drift_m']==0.
    assert d['patch_velocity_change_mps']<1.e-12
    assert kind(np.array([0.,0.,-.1,0.,0.]),1)=='unlocked +'
