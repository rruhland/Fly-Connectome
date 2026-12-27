import pytest
import numpy as np
from scripts.continual import release_coverage as prior
from scripts.continual import wider_table as m, wider_table_score as score


def test_only_external_focal_changes():
    camera = m.camera.Rig()
    lens = camera.table()
    wrist = m.camera.Frame(None,np.zeros(3),np.eye(3))
    raw = camera.wrist(wrist)
    original = prior.path(2,80)
    with m.config(2) as log:
        assert prior.path(2,80)==m.path(2)!=original
        other = camera.table()
        assert log==[lens.focal]
        assert other.focal==pytest.approx(m.SCALE*lens.focal)
        np.testing.assert_array_equal(other.axes,lens.axes)
        np.testing.assert_array_equal(other.eye,lens.eye)
        np.testing.assert_array_equal(camera.wrist(wrist).axes,raw.axes)
        assert camera.wrist(wrist).focal==raw.focal
    assert camera.table().focal==lens.focal and prior.path(2,80)==original


def test_counts_exclude_future_frames():
    frames = [dict(gate=dict(read=k),ball=True,face=k!=0) for k in (-1,0,1)]
    assert score.held(dict(detections=frames))==dict(held=2,visible=2,both=1)


def test_wide_records_preserve_permissions():
    d = m.pair.read(score.RESULT)
    assert len(d["rows"])==24 and len(d["holds"])==4
    for r in d["rows"]:
        a,b = r["normal"],r["wider"]
        assert a["height"]==b["height"] and b["same_ready"]
        assert b["n"]>=a["n"]
        if a["onset"] is not None:
            assert b["onset"] is not None
        assert not r["proof"]["removed"]
    assert sum(r["wider"]["onset"] is not None and not r["normal"]["frame"]["both"]
               for r in d["rows"])==4


def test_held_stays_idle():
    for i in range(24,28):
        r, = m.pair.read(m.path(i))
        assert r["level"] is None and not any(t["started"] for t in r["trace"])
