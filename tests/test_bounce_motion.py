import numpy as np
import pytest

from scripts.continual.bounce_motion import motion_report


class Arm:
    @staticmethod
    def pose(q):
        # 10 mm per degree of wrist flex.
        return np.column_stack((q[:,:2],np.rad2deg(q[:,3])*.01))


def record(motion):
    def row(i,d):
        return dict(sampled=i/30,q=np.deg2rad([0,0,0,d,0,0]),
                    ref=np.zeros(6),issued=np.deg2rad([0,0,7,2,0,0]))
    rows = [row(i,d) for i,d in enumerate(motion)]
    return dict(active=0.,exchanges=[row(-1,10),*rows[:-1]],terminal_feedback=rows[-1])


def test_late_response_includes_final_read_only_feedback():
    from scripts.bouncing.console import motion_text
    data = record([0,0,0,.1,.3,.5])
    m = motion_report(data,Arm())
    assert m["span_ms"]==167
    assert m["response_ms"]==[None,None,None,133,None]
    assert m["estimated_lift_mm"]==5 and m["estimated_up_mm_s"]==60
    assert m["target_deg"][2]==7 and m["travel_deg"][2]==0
    summary,lines = motion_text(m)
    assert "5.0 mm" in summary and "133 ms" in lines
    data["exchanges"].append(data["terminal_feedback"])
    assert motion_report(data,Arm())==m


@pytest.mark.parametrize("motion",([0,0,.4,0],[0,-.4,-.5],[0,.3],[0,.1,.22]))
def test_no_confirmed_response_for_spikes_opposite_or_short_traces(motion):
    assert motion_report(record(motion),Arm())["response_ms"][3] is None


def test_reversal_and_gap_censor_response():
    data = record([0,0,.3,.4])
    data["exchanges"][2]["issued"][3] = -.1
    assert motion_report(data,Arm())["response_ms"][3] is None
    data = record([0,.3,.4])
    data["terminal_feedback"]["sampled"] += 1
    m = motion_report(data,Arm())
    assert m["response_ms"][3] is None and m["estimated_up_mm_s"] is None
    data["active"] = None
    assert motion_report(data,Arm()) is None


def test_no_motion_over_a_sustained_change_is_visible_after_hold():
    from scripts.bouncing.console import motion_text
    data = record([0,0,.1,.4,.8,1.3,1.5])
    report = motion_report(data,Arm())
    assert "Output cap" not in motion_text(report)[1]
    for row in data["exchanges"]:
        row.update(wrote=True,output_caps_raw=[160,150,150,150,160,80])
    data["exchanges"][-1]["output_caps_raw"][2] = 110
    measured = motion_report(data,Arm())
    assert measured["pitch_cap_range_raw"]==[110,150]
    assert "Output cap 110–150 raw" in motion_text(measured)[1]
    assert report["flat_feedback_ms"]==[None,None,200,None,None]
    assert "flat 200 ms" in motion_text(report)[1]
    data["terminal_feedback"]["q"][2] = np.deg2rad(.18)
    assert motion_report(data,Arm())["flat_feedback_ms"][2]==200
    data["terminal_feedback"] = None
    assert motion_report(data,Arm())["flat_feedback_ms"][2]==167


@pytest.mark.parametrize("change",["moving","gap","small","reversal"])
def test_flat_feedback_requires_continuity_and_a_resolved_request(change):
    data = record([0]*7)
    middle = data["exchanges"][4]
    if change=="moving":
        data["terminal_feedback"]["q"][2] = np.deg2rad(.26)
    elif change=="gap":
        middle["sampled"] += .025
    elif change=="small":
        middle["issued"][2] = np.deg2rad(.4)
    else:
        middle["issued"][2] *= -1
    assert motion_report(data,Arm())["flat_feedback_ms"][2] is None
