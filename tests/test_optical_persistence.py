import numpy as np
import pytest
from scripts.continual import guarded_read as guard, optical_persistence as optics


def recording():
    return dict(start_ns=0,ticks=12,encoders=[
        dict(sample_ns=guard.shadow.clock(t),ready_ns=guard.shadow.clock(t),q=[0.]*5)
        for t in range(0,12,2)])


def test_round_up_to_write_at_or_after_delivery():
    assert guard.exchange(0,0)==4
    assert guard.exchange(guard.shadow.clock(2),0)==6
    assert guard.exchange(guard.shadow.clock(3),0)==6
    assert guard.exchange(50_000_001,0)==8
    assert guard.exchange(50_000_001,1)==6


def test_arrival_at_expiry_does_not_refresh_track():
    x = np.array([0.,0.,1.,0.,0.,-1.])
    pending = {4:(55_000_000,0,x),6:(93_000_000,guard.shadow.clock(2),x)}
    report = guard.rehearse(recording(),pending)
    assert report['stop']==8 and report['reason']=='expired'
    pending[6] = (100_000_000,guard.shadow.clock(2),x)
    assert guard.rehearse(recording(),pending)['stop']==6
    for t,end in [(6,100_000_001),(7,93_000_000),(8,93_000_000)]:
        with pytest.raises(ValueError):
            guard.rehearse(recording(),{t:(end,guard.shadow.clock(2),x)})


def test_prediction_scored_before_learning_and_reset_across_missing_frames():
    m = optics.Trust()
    s = optics.Stream(m,'cold')
    x = np.array([0.,0.,1.,0.,0.,-1.])
    y,err = s.observe(x)
    np.testing.assert_array_equal(y,x)
    y[0] = 1.
    assert x[0]==s.b[0]==0. and err is None
    assert s.observe(x)[1] is None and m.n==0
    np.testing.assert_array_equal(s.weight,[.5]*3)
    expected = np.abs(s.prediction-x[3:])
    np.testing.assert_array_equal(s.observe(x)[1],expected)
    assert m.n==1 and np.all((s.weight>=0)&(s.weight<=1))
    assert s.observe(None)==(None,None)
    assert s.pending is None and s.observe(x)[1] is None and m.n==1
    frozen = optics.Stream(m,'frozen')
    for _ in range(4):
        frozen.observe(x)
    assert m.n==1


def test_raw_exact_and_invalid_observations_rejected():
    s = optics.Stream(optics.Trust(),'raw')
    for i in range(4):
        x = np.arange(6.)+i
        np.testing.assert_array_equal(s.observe(x)[0],x)
    for x in [np.zeros(5),np.full(6,np.nan)]:
        with pytest.raises(ValueError):
            s.observe(x)
