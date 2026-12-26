"""CL1470. Keep camera reference, scale and time separate."""
import pytest

from scripts.continual.desk_impulse import Marks, desk_stream, position, windows


def test_missing_point_or_long_interval_breaks_velocity():
    mark = Marks()
    assert mark.observe(-.01, (0., .08)) is None
    assert mark.observe(.03, (.01, .06))["vz"] == pytest.approx(-.5)
    assert mark.observe(.06, None) is None
    assert mark.observe(.09, (.03, .08)) is None
    assert mark.observe(.18, (.04, .06)) is None
    with pytest.raises(ValueError):
        mark.observe(.18, None)


def test_lift_requires_bracketing_read():
    samples = [(0,0,0), (33,2,5), (66,4,10)]
    assert position(samples, -11, 0) == (0., 0.)
    assert position(samples, 16.5, 33) == (1., 2.5)
    with pytest.raises(ValueError):
        position(samples, 40, 45)


def test_activated_read_can_include_a_negative_frame_stamp():
    common = dict(point="1", wrist="0", retained="0", ball_radius_ratio="1.5", dx_r="2")
    frames = [dict(common, frame_ms="-48", read_ms="-32", gap_r="6"),
              dict(common, frame_ms="-16", read_ms="0", gap_r="5")]
    joints = [dict(read_ms=0, lift_mm=0, enc_shoulder_deg=0, enc_elbow_deg=0, enc_wrist_deg=0)]
    (before, active) = desk_stream(frames,joints)
    assert not before[1] and active[1]
    assert active[2][0] == pytest.approx(dict(t=.484, y=.04, z=.10, vz=-.625))
    assert list(desk_stream(frames,joints,flag="retained"))[-1][2] == [None]


def test_window_requires_descent_and_uses_following_marks():
    stream = [dict(t=.5+t/1000, vz=v) for t,v in
              [(0,1.),(32,-1.),(64,.8),(96,0.),(128,-.7),(224,-.7),(256,.3),(288,0.)]]
    assert windows(stream) == [[64.,96.,128.],[256.,288.]]
