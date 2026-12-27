import numpy as np
import pytest

from scripts.continual import arm_kernel as m


def example():
    u = np.arange(12.)[:,None]*np.ones((1,3))
    q = np.vstack((np.zeros(3),.5*u))
    return m.Movement(u,q,np.zeros(3))


def state():
    return np.r_[np.zeros(24),np.eye(24).ravel()]


def test_samples_are_aligned_to_last_issued_change():
    x,y = example().features()
    np.testing.assert_array_equal(x[:3,0],[[0.]*8,[1.]+[0.]*7,[1.,1.]+[0.]*6])
    np.testing.assert_array_equal(y[:,0],x[:,0,0]*.5)
    with pytest.raises(ValueError):
        m.Movement(example().u,example().u,np.zeros(3))


def test_pending_mean_assumes_no_next_write():
    a = np.full((3,8),.5)
    u = np.zeros_like(a)
    u[:,0],u[:,7] = 2.,4.
    np.testing.assert_allclose(m.predict(a,u,2),4.)
    with pytest.raises(ValueError):
        m.predict(a,u,0)


def test_changing_future_commands_cannot_change_the_first_forecast():
    a,b = example(),example()
    b.u[2:] *= -11
    assert m.errors(a,state())[0]==m.errors(b,state())[0]
    assert m.errors(a,state())[1]==m.errors(b,state())[1]


def test_no_movement_no_lesson_and_no_retrieval():
    assert m.lesson(None,state()) is None
    assert m.select(example(),[None]).tolist()==[0.]
    w = m.lesson(example(),state())
    np.testing.assert_array_equal(m.combine(state(),[w],[0.]),state())
    assert 0<m.select(example(),[w]).sum()<=1.
    with pytest.raises(ValueError):
        m.combine(state(),[w],[1.2])


def test_archived_forecast_gate_and_action_gate():
    # Load the earlier study separately to limit nested pytest imports.
    import scripts.continual.table_observer  # noqa: F401
    from scripts.continual import arm_kernel_score as s
    a = s.pair.read(s.ROOT/'action.json.gz')
    d = s.pair.read(s.ROOT/'results.json.gz')
    for k,(_,width) in s.SIZE.items():
        q = a['stats'][k]
        assert 4*q['before'][1]>=q['active']
        stats = s.summarize(d['panels'][k]['rows'],width)
        assert not stats['passed'] and stats==d['panels'][k]['stats']
