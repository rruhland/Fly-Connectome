import numpy as np
import pytest

from scripts.continual import travel_attention as m


def test_nearest_ties_survive_and_no_eligible_neighbor_is_silent():
    ix,w = m.weights(np.r_[np.full(9,.4),np.inf])
    assert len(ix)==9 and w.sum()==pytest.approx(1.)
    out = m.retrieve(np.zeros(3),np.ones((3,3)),np.ones(3),np.zeros(3,bool),True)
    assert not out.any()


def test_motion_is_invariant_to_absolute_origin():
    a,b = m.History(),m.History()
    for t in range(4):
        for i,j in zip(a.query(np.ones(3),np.full(3,t)),b.query(np.ones(3),np.full(3,100.+t)),strict=True):
            np.testing.assert_array_equal(i,j)
    with pytest.raises(ValueError):
        a.query(np.ones(3),[np.inf]*3)


def test_delayed_prediction_precedes_target_and_resets_at_boundary():
    from scripts.continual import travel_attention_score as s
    u = np.ones((7,3))
    q = np.arange(24.).reshape(8,3)
    def play(q):
        return s.forecast([(0,'desk',0,'x',u,q),(0,'table',1,'y',u,q)])
    current = play(q)
    changed = q.copy()
    changed[4:] *= 5.
    altered = play(changed)
    for j in range(4):
        for name in s.ROLES:
            np.testing.assert_allclose(current[j]['predictions'][name],altered[j]['predictions'][name])
    assert not current[1]['predictions']['shared'].any()
    assert current[2]['predictions']['shared'].any()
    assert not current[6]['predictions']['reset'].any()
    assert current[6]['predictions']['shared'].any()


def test_table_timing_excludes_the_second_unissued_command():
    from scripts.continual import travel_attention_score as s
    u = np.arange(15.).reshape(5,3)
    v = u.copy()
    v[2:] *= 3.
    assert np.array_equal(s.timing.known(u)[0],s.timing.known(v)[0])
    assert not np.array_equal(s.timing.known(u)[1],s.timing.known(v)[1])


def test_missing_support_gives_the_continuation_only():
    from scripts.continual import travel_attention_support as s
    a = np.array([1.,2.,3.])
    _,mass,y,_,_ = s.estimate(np.zeros(1),np.array([False]),np.ones((1,3)),np.ones(1),a)
    np.testing.assert_array_equal(y,a)
    assert mass==0.
