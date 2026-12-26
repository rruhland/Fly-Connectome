import numpy as np
import pytest
from scripts.continual import flight_persistence as model, image_shift as image
from scripts.continual.desk_landmarks import Mark


def test_unseen_and_no_observation():
    state = model.Memory()
    state.learn(2,dict(adjusted=None),None,[1])
    assert state.read(4)==(4,[1/3]*3)
    state.learn(2,dict(adjusted=2),0,[1])
    state.learn(2,dict(adjusted=2),None,[1])
    assert state.entries==[(2,2),(2,1)]


def test_invariant_under_change_of_reference():
    history = [(1,3),(1.5,4),(-4,-1)]
    y,p = model.infer(history,2)
    z,q = model.infer([(a+7,b+7) for a,b in history],9)
    np.testing.assert_allclose([y+7,*p],[z,*q])


def test_separate_sources_of_change():
    common = [(-6,-3),(-2,1),(2,5),(6,9)]*2
    local = [(-4,-7),(4,7)]*4
    noisy = [(4,1),(4,7)]*4
    for k,history in enumerate((common,local,noisy)):
        value,prob = model.infer(history,-4)
        assert prob[k]>.9
        assert abs(value-(-1,-7,-4)[k])<.5


def test_finite_history():
    state = model.Memory()
    for i in range(model.WINDOW+2):
        state.learn(0,dict(adjusted=i%2),0,[0])
    assert len(state.entries)==model.WINDOW
    assert state.read(1)==model.infer([(1000,0)]+state.entries,1)


def marks(x):
    return [Mark(i*30,i*30,g,v) for i,(g,v) in enumerate(zip([6,1,4,1,3],[1.,1.,1.,x,x]))]


def test_current_flight_cannot_change_current_estimate():
    a,b = [list(image.session([(1,marks(2)),(2,marks(q)),(3,marks(0))])) for q in (-3,4)]
    assert a[1]['predicted']==b[1]['predicted']
    assert a[2]['predicted']['learned']!=b[2]['predicted']['learned']
    assert a[2]['predicted']['latest']==-3


def test_requires_a_confirmed_low_and_initial_detection():
    missing = [Mark(0,0,None,None),*marks(2)[1:]]
    rows = list(image.session([(1,marks(2)[:-1]),(2,missing),(3,marks(1))]))
    assert rows[0]['observed'] is None
    assert rows[1]['predicted'] is None
    assert rows[-1]['prior']==0
    assert image.summarize(rows)==dict(attempts=3,usable=1,later=0)
    with pytest.raises(ValueError):
        list(image.session([(1,marks(2)[::-1])]))


def test_two_views_can_leave_ambiguity():
    # Both a common displacement and two similar local effects explain it.
    v,p = model.infer([(-4,-1),(4,7)]*4,-4)
    assert abs(v+1)<.5
    assert p[0]>p[1]>.1 and p[2]<.01
