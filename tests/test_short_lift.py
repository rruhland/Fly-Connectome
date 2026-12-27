"""CL1885. Mechanical diagnostic checks independent of simulator installation."""
import json

import numpy as np

from scripts.continual import short_lift as base, short_lift_extremes as ext


def test_offsets_do_not_move_before_permission():
    v = np.arange(12).reshape(4,3)
    exact,early,late = base.shifted(v,6)
    np.testing.assert_array_equal(exact[:4],v)
    np.testing.assert_array_equal(early[:2],v[2:])
    np.testing.assert_array_equal(late[2:],v)
    assert not late[:2].any() and not early[2:].any()


def test_limit_and_last_age_cap():
    x = np.tile([4.,0.],(14,1))
    x[-1,1]=.10
    y = base.project(ext.rates(len(x)),x,np.zeros(3),np.zeros(3),np.zeros(3))
    assert abs(y).max()<=34
    v = np.diff(y,axis=1,prepend=0)
    assert abs(v).max()<=8 and abs(v[:,-1]).max()<=4
    assert abs(np.diff(v,axis=1,prepend=0)).max()<=4


def test_speed_and_height_must_coincide():
    h=np.zeros((2,3,5))
    h[:,1:,:4] = [.051,.045,0.,.3]
    h[0,2,0]=.05
    h[1,2,1]=.044
    n,rises,fast,valid=base.counts(h,.4)
    np.testing.assert_array_equal(n,[1,1])
    np.testing.assert_array_equal(rises,[True,False])
    np.testing.assert_array_equal(fast,[False,True])
    np.testing.assert_array_equal(valid,[False,True])
    assert not base.counts(h,.3)[0].any()


def test_target_permissions_and_missing_cue():
    e=dict(r=dict(start=2),frames=[dict(effect=dict(n=k)) for k in (0,0,1,1)])
    assert base.cues(e)==[2,4,None]


def test_observed_bounds_and_offsets():
    d=json.loads((base.ROOT/"summary.json").read_bytes())
    assert len(d["donors"])==111
    assert d["all"]["start"]["all"]["available"]==22
    assert d["extreme"]["start"]["all"]["pair"]==4
    assert d["extreme"]["start"]["all"]["strong"]==2
    assert d["all"]["second"]["all"]["robust"]==0
