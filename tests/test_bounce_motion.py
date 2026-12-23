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
