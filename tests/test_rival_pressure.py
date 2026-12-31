import numpy as np
import pytest
from scripts.continual import rival_pressure as policy,rival_pressure_aim as aim
from scripts.continual.rival_pressure_live import candidate
from scripts.continual.rival_pressure_score import permit,hanging,following


def test_symmetry_and_direction():
    f=np.array([.28,.94,.42,-.62,-3.1,.5])
    flipped=f*np.array([-1,1,1,-1,1,1])
    with np.load(policy.PRACTICE) as d:
        m=aim.train(d)
    assert m.weight(f)==m.weight(flipped)
    change=m.direction@m.effect
    assert change[0]>0 and change[1]>0 and change[2]<0 and change[3]>0 and change[4]>0
    assert np.linalg.norm(m.direction)<2.000001
    with pytest.raises(ValueError):
        m.weight([0.,0.,1.,0.,np.nan,0.])


def test_no_action_before_settled_wide_swing():
    assert candidate("wide",None)
    for role,pending in (("wide",1),("opening",None),("low",None),("rejoin",None)):
        assert not candidate(role,pending)


def test_zero_strength_exact_and_clipped_action():
    with np.load(policy.PRACTICE) as d:
        m=aim.train(d)
        for f,ref,z in zip(d["f"][::23],d["ref"][::23],d["code"][::23],strict=True):
            limits=np.array([[.086666667]*5,[-2.]*5,[2.]*5])
            a=m.commands(f,z,ref,limits,"stock")
            np.testing.assert_array_equal(a,policy.motor.motion.approach(z,ref,limits,lag=1.5))
            assert 0.<=m.weight(f)<=1.
            for mode in policy.STRENGTH:
                u=m.commands(f,z,ref,limits,mode)
                assert u.shape==a.shape and np.abs(u).max()<=.8


def test_thresholds_and_missing_next():
    assert hanging(dict(win=True,exit=[0.,0.,0.,2.69,3.61]))
    assert not hanging(dict(win=False,exit=None))
    assert not hanging(dict(win=True,exit=[0.,0.,0.,2.7,3.61]))
    game={"points":[{"placements":{"delivered":[{},{"near_landed":True}]}}]}
    assert following(game,dict(point=0,leg=0)) is True
    assert following(game,dict(point=0,leg=1)) is None
    a=dict(median=7.,above_two=20)
    b=dict(median=8.,above_two=20)
    assert not permit(b,a,dict(trim=-3))
    assert permit(b,a,dict(trim=1))
    assert not permit(a,b,dict(trim=1))
