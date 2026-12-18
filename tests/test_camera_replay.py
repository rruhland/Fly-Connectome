import json
import pytest
import numpy as np
from scripts.continual.camera_replay import reject,audit,lens


def good():
    return dict(wrist_ns=20_000_000,outside_ns=20_000_000,encoder_ns=20_000_000,ready_ns=70_000_000)


@pytest.mark.parametrize('change,reason',[
    (dict(wrist_ns=24_000_001),'skew'),(dict(ready_ns=70_000_001),'age'),
    (dict(encoder_ns=1),'registration'),(dict(ready_ns=0),'clock'),
    (dict(encoder_ns=float('nan')),'clock')])
def test_reject_before_loading(tmp_path,change,reason):
    (tmp_path/'frames.json').write_text(json.dumps([good()|change]))
    assert audit(tmp_path)['counts']=={reason:1}


def test_repeat():
    assert reject(good()) is None
    assert reject(good(),good())=='order'


def test_missing_and_bad_data(tmp_path):
    (tmp_path/'frames.json').write_text(json.dumps([good()|dict(file='missing.npy')]))
    with pytest.raises(FileNotFoundError):
        audit(tmp_path)
    np.save(tmp_path/'missing.npy',np.zeros(3))
    with pytest.raises(ValueError):
        audit(tmp_path)


def test_reflected_camera():
    with pytest.raises(ValueError):
        lens(dict(eye=[0]*3,rotation=-np.eye(3),focal=360))


def test_overrun_never_emits_positions(tmp_path):
    from scripts.continual.drop_preflight import preflight
    cam = dict(rotation=np.eye(3).tolist(),eye=[0]*3,focal=300)
    rows = [{k:v+i*33_333_333 for k,v in good().items()}|dict(
            file='pair.npy',outside=cam,wrist=cam) for i in range(4)]
    (tmp_path/'frames.json').write_text(json.dumps(rows))
    np.save(tmp_path/'pair.npy',np.zeros((2,480,640,3),np.uint8))
    stamps = iter([0,93_000_000,93_000_000,97_000_000])
    report = preflight(tmp_path,detect=lambda *args:(np.ones(3),'both'),now=stamps.__next__)
    assert [r['status'] for r in report['frames']]==['late','backlog','backlog','available']
    assert all('position' not in r for r in report['frames'][:3])


def test_compiled_white():
    from scripts.continual import ball_color,drop_silhouette,fast_white
    y,x = np.ogrid[:480,:640]
    frame = np.zeros((480,640,3),np.uint8)
    for color in ([200,200,200],[230,225,213]):
        frame[(x-126)**2+(y-144)**2<22**2] = color
        for v in (frame,frame[:,::-1]):
            a = ball_color.neutral(v) or drop_silhouette.ball(v)
            b = fast_white.white(v)
            np.testing.assert_array_equal(a.center,b.center)
            assert a.radius==b.radius
    assert fast_white.white(np.zeros_like(frame)) is None
