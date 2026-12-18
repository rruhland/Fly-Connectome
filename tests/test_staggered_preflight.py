import numpy as np
from scripts.continual import staggered_preflight as preflight


def test_use_capture_time_weight_and_no_extrapolation():
    a,b = (3,np.ones((2,3))),(11,3*np.ones((2,3)))
    np.testing.assert_array_equal(preflight.interpolate(a,b,5),1.5*np.ones((2,3)))
    assert preflight.interpolate(a,b,2) is None
    assert preflight.interpolate(a,b,12) is None
    assert preflight.interpolate(a,(45_000_000,b[1]),10) is None
    assert preflight.interpolate(None,b,11) is b[1]


def test_bad_pose_time_and_repeated_clock():
    row = dict(outside_ns=0,wrist_ns=16_000_000,encoder_ns=16_000_000,ready_ns=33_333_333)
    assert preflight.validate(row,None) is None
    assert preflight.validate(row,row)=='order'
    assert preflight.validate(dict(row,ready_ns=12),None)=='clock'
    assert preflight.validate(dict(row,encoder_ns=34_000_000,ready_ns=38_000_000),None)=='registration'


def test_stall_withholds_position_and_discards_old_wrist(tmp_path):
    np.save(tmp_path/'p.npy',np.zeros((2,480,640,3),dtype=np.uint8))
    cam = dict(eye=[0,0,0],rotation=np.eye(3).tolist(),focal=330)
    rows = [dict(outside_ns=t,wrist_ns=t+16_000_000,encoder_ns=t+16_000_000,ready_ns=t+34_000_000,
                 outside=cam,wrist=cam,file='p.npy') for t in range(0,5*33_000_000,33_000_000)]
    def detect(cams,rgb,row,prev):
        return np.ones(3),np.ones(3) if prev else None,(row['wrist_ns'],np.ones((2,3)))
    r = preflight.replay(tmp_path,rows,detect=detect,now=lambda:0,stall=lambda i:80_000_000 if i==0 else 0)
    assert [v['status'] for v in r['frames']]==['late','backlog','outside','both','both']
    assert all('both' not in v and 'outside' not in v for v in r['frames'][:2])
