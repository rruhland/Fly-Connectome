import numpy as np
import pytest

from scripts.continual import achieved_motion,compact_updates,phase_memory,compact_guard
from scripts.continual import optic_departure,face_center


def test_fast_memory_updates_match_through_multiple_window_rollovers():
    rng = np.random.default_rng(533)
    initial = achieved_motion.Policy(np.linspace(.01,.1,5))
    fast = compact_updates.Compact.from_prior(initial)
    for t in range(100):
        q,r,u = rng.normal(size=(3,5))
        for m in initial,fast:
            m.observe(q,r,t%5!=0)
            m.record(u)
        for field in ('previous','state','recent','gram','target','n'):
            np.testing.assert_array_equal(getattr(initial,field),getattr(fast,field))
    with pytest.raises(ValueError):
        compact_updates.Compact.from_prior(initial)
    fast.reset()
    assert not len(fast.recent) and fast.previous is None
    np.testing.assert_array_equal(initial.gram,fast.gram)


def test_relative_shift_uses_first_sample_and_no_unissued_writes():
    model = phase_memory.Memory(np.zeros((5,6)))
    model.issue(np.full(5,4*phase_memory.UNIT))
    assert model.shift==0.
    np.testing.assert_allclose(model.observe(np.full(5,-2.)),np.full(5,-2.))
    assert model.shift==pytest.approx(40/96)
    np.testing.assert_array_equal(model.pair(True)[1],0)
    model.issue(np.zeros(5))
    np.testing.assert_array_equal(model.d[0],[0,0,4,0,0,0])


def test_compact_restoration_is_scoped_and_expiry_still_applies():
    guard = compact_guard.prior
    original = guard.shadow.snapshot.restore
    with compact_guard.install():
        assert isinstance(guard.shadow.snapshot.restore(slow=True).player.model,compact_updates.Compact)
        data = dict(start_ns=0,ticks=20,encoders=[
            dict(sample_ns=guard.shadow.clock(max(0,2*t-1)),ready_ns=guard.shadow.clock(max(0,2*t-1)),
                 q=[.01]*5) for t in range(10)])
        result = guard.check(data,{},2_000_000,cost=lambda t:(1_000_000,2_000_000))
        assert result['reason']=='no_track' and not result['moves']
    assert guard.shadow.snapshot.restore is original


def test_visible_departure_requires_consecutive_readings_on_near_side():
    a,b = [0.,-1.,1.,1.,1.,2.],[0.,-1.,1.,2.,3.,1.]
    assert optic_departure.label([a,None,b]) is None
    i,v = optic_departure.label([a,None,a,b,a])
    assert i==3
    np.testing.assert_array_equal(v,b[3:])


def test_tracking_features_do_not_read_the_future():
    path = np.arange(240).reshape(48,5)
    indices = np.array([1,3,15,29])
    expected = face_center.features(path,indices)
    assert expected.shape==(4,5,20)
    for i,k in enumerate(indices):
        np.testing.assert_array_equal(face_center.features(path[:k+1],np.array([k]))[0],expected[i])
