import numpy as np
import pytest
from scripts.continual import speed_shortfall as m
from scripts.continual import speed_shortfall_score as score


def test_no_lesson_no_change():
    x = np.zeros((4,35))
    w = np.ones((2,*m.SHAPE))
    a = m.apply(x,w,m.basis([{}]*4,None),[1]*3)
    assert not a.any()
    assert m.basis([],1.)[0].shape==(0,4)
    with pytest.raises(ValueError):
        m.apply(x,w[:,:2],m.basis([],None),[0]*3)


def test_previous_lessons_only():
    a,b = [0]*3,[1]*3
    mem = m.Memory()
    for evidence in (None,dict(ratio=0),dict(ratio=np.inf)):
        mem.add(a,a,evidence)
    assert mem.choose(a,a,"carry")== (None,None)
    mem.add(a,a,dict(ratio=.53))
    mem.add(b,a,dict(ratio=.74))
    assert mem.choose(a,a,"carry")== (0,.53)
    assert mem.choose(a,a,"recent")== (1,.74)
    assert mem.choose(a,a,"exchange")== (1,.74)
    assert mem.choose(a,a,"constant")== (0,.69)
    assert mem.choose(a,a,"reset")== (None,None)
    with pytest.raises(ValueError):
        mem.choose(a,a,"truth")


def test_shortfall_sign_and_prefix():
    frames = [dict(opening=dict(rise=1.,ratio=.5),choice=dict(originalH=i)) for i in (8,5,2,0)]
    a,d = m.basis(frames,.45)
    assert d>0>m.basis(frames,.84)[1]
    assert m.basis(frames,.45,True)[1]==-d
    np.testing.assert_array_equal(a[:2],m.basis(frames[:2],.45)[0])
    w = np.ones((2,*m.SHAPE))
    x = np.zeros((len(frames),35))
    y = m.apply(x,w,(a,d),np.zeros(3))
    assert not x.any() and not y[:,:,:2].any()
    assert np.all(y[:,:,2::11]>0)


def test_logged_controls():
    rows = score.pair.read(score.RESULT)["rows"]
    assert len(rows)==216
    for r in rows:
        if r["i"]%(6 if r["panel"]=="original" else 4)==0:
            assert all(j is None for j,v in r["before"].values())
        assert r["reset"]["first"] is None
        if r["before"]["carry"][0] is None:
            assert not r["different"]["reset"]
    assert [sum(r[k]["n"] for r in rows[48:168]) for k in m.ROLES]==[182,190,182,178,190,181]
