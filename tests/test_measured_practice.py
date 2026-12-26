import numpy as np
import pytest

from scripts.continual import measured_practice as study
from scripts.continual import measured_practice_score as score


def test_read_actual_trajectory_at_fractional_meet():
    u = np.arange(5)*.001
    v = .03-u
    ref = np.linspace(-.25,.25,5)
    c = np.r_[u*7.75+4*v,v,.25]
    j = np.arange(25)[:,None]
    q = ref+j*.002+j**2*.0003
    row = study.sample(c,12,q,ref)
    np.testing.assert_allclose(row[:,:2],np.stack([u,v],axis=1),atol=1.e-12)
    np.testing.assert_allclose(row[:,2]+ref+c[:5],q[12]*.75+q[13]*.25)
    np.testing.assert_allclose(row[:,3]+v,.002+.0006*12.25)
    assert study.sample(c,12,q[:14],ref) is None
    assert study.sample(c,7,q,ref) is None


def test_recover_axis_specific_tracking():
    rng = np.random.default_rng(1505)
    u,v,q = rng.normal(size=(3,400,5))
    w = rng.normal(size=(5,2,2))
    p,m = study.delivered(u,v,q,w)
    x = np.stack([u,v,p-q,m-v],axis=-1)
    np.testing.assert_allclose(study.fit(x),w,atol=2.e-5)
    x[20,1,3] = np.nan
    with pytest.raises(ValueError):
        study.fit(x)


def test_zero_error_model_preserves_prior_objective(monkeypatch):
    class Arm:
        def pose(self,q):
            return np.c_[q[:,:3],np.sin(q[:,2:])]
    from functools import partial
    terminal = np.full(5,.065)
    f = np.array([.15,1.1,.36,.1,-3.7,-.35])
    z = np.random.default_rng(1).uniform(-1,1,size=(12,12))
    args = (z,Arm(),np.ones(3)*.02,np.arange(5)*.21,terminal*.5,f,np.stack([terminal,-terminal,terminal]))
    monkeypatch.setattr(study.old.fit,'endpoints',partial(study.expanded.endpoints,terminal=terminal))
    expected = study.old.residual(*args)
    actual = study.residual(*args,model=np.zeros((5,2,2)),terminal=terminal)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1.e-12)
    changed = study.residual(*args,model=np.ones((5,2,2))*.1,terminal=terminal)
    np.testing.assert_array_equal(changed[:,7:],expected[:,7:])
    assert not np.allclose(changed[:,:7],expected[:,:7])


def test_keep_three_height_displacement_distinct():
    rows = []
    for i in range(3):
        arms = {k:dict(legal=True,wins=[True,i==j,True],exit=[0,1+j,2],contact=True)
                for j,k in enumerate(score.ARMS)}
        rows.append(dict(game=i,id=5+i,leg=0,medium=dict(arms=arms)))
    a = score.condition(rows,'medium')['measured']
    assert (a['legal'],a['stable'])==(3,1)
    assert a['stable_against']['alternative']['saved']==[[7,0]]
    assert a['stable_against']['alternative']['lost']==[[5,0]]
    assert a['exit_change']==[0.,0.,0.]
