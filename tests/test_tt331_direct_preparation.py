from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt331_direct_preparation as pupil


def test_two_fresh_packets_and_weak_then_robust_handoff():
    core=pupil.PublicGate(np.zeros(6))
    look=np.array([.2,-.50,.9,.05,-2.9,.6])
    q=np.zeros(6)
    def step(t,notes=()):
        e=SimpleNamespace(latest=SimpleNamespace(time=t*pupil.DT,bounced=False))
        return core.observe(t,e,look,q,q,q,notes)
    assert step(0) is None
    assert step(2) is None
    first=step(4)
    assert first is not None and len(first)==pupil.FEATURES
    assert step(6,[{'chosen':'weak','robust':1}]) is not None
    assert step(8,[{'chosen':'strong','robust':2}]) is None
    assert step(10) is None
    core.reset()
    assert step(12) is None


def test_equal_weight_for_distinct_releases_and_anonymous_support():
    x=np.ones((2,pupil.FEATURES))
    y=np.ones((2,pupil.LANE))*.1
    ex=dict(features=x.tolist(),residual=y.tolist(),early=[True,True])
    a={4083:[ex,ex,ex],8751:[ex]}
    features,residuals,support,early,group=pupil.group_features(a)
    assert set(group)=={0,1}
    assert np.allclose((features[group==0]**2).sum(axis=0),(features[group==1]**2).sum(axis=0))
    w,stamps,groups=pupil.fit(a)
    signal=pupil.residual(x[0],w,stamps,groups)
    blind=pupil.residual(x[0],w,stamps,groups,blind=True)
    assert np.linalg.norm(signal)>0
    assert np.isclose(np.linalg.norm(signal),np.linalg.norm(blind))
    assert not np.array_equal(signal,blind)
    assert np.all(pupil.residual(x[0],w,stamps,groups*0)==0)
