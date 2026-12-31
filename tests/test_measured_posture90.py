import numpy as np
import pytest

from scripts.continual import measured_posture90 as player

FIT=dict(response=[.6,.005,.004,.003],readout=[[0,-5,0],[0,-8,0],[0,-10,0]],
         shortfall=[[-1,-2,-3],[1,2,3]])
ZERO=np.zeros(3,int)


def sample(req,y=.18,measured=None):
    return [0,y,2,.7,.91,*(measured if measured is not None else req),*req]


def test_cold_neutral_and_first_lesson():
    for rule in player.ROLES:
        m=player.Memory(FIT,rule)
        np.testing.assert_array_equal(m.propose(),ZERO)
        saved=m.save()
        assert not m.receive(None,ZERO)
        assert m.save()==saved
        assert m.receive(sample(ZERO),ZERO)==(rule!="neutral")
        pose=m.propose()
        assert np.max(abs(pose))<=16
        if rule=="opposite":
            assert np.all(pose>0)
        elif rule=="neutral":
            assert np.all(pose==0)
        else:
            assert np.all(pose<0)


def test_measurement_and_shortfall_are_separate():
    models=[]
    for rule in ("carry","requested","without_inverse"):
        m=player.Memory(FIT,rule)
        m.receive(sample(ZERO),ZERO)
        measured=np.array([-2,-3,-4])
        r=m.propose()
        assert m.receive(sample(r,.11,measured),r)
        models.append(m)
    carry,requested,noinv=models
    assert carry.extra==noinv.extra!=requested.extra
    assert np.all(carry.propose()<noinv.propose())
    np.testing.assert_array_equal(carry.predict(),noinv.predict())


def test_non_receipt_and_corrupt_motion():
    m=player.Memory(FIT)
    for key,bad in ((0,1.02),(1,np.inf),(2,np.nan),(5,1.2),(6,-40.)):
        e=sample(ZERO)
        e[key]=bad
        assert not m.receive(e,ZERO)
    with pytest.raises(ValueError):
        m.receive(sample(ZERO+1),ZERO)
    with pytest.raises(ValueError):
        m.receive(sample(ZERO+1),ZERO+1)
    assert m.n==0


def test_first_and_later_updates():
    a,b=player.Memory(FIT),player.Memory(FIT,"first")
    for m in (a,b):
        m.receive(sample(ZERO),ZERO)
        for _ in range(6):
            r=m.propose()
            m.receive(sample(r,-.23),r)
    assert a.n==7 and b.n==1
    assert np.all(a.propose()>0) and np.all(b.propose()<0)
