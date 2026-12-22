import numpy as np
import pytest

from scripts.bouncing.contact_score import match
from scripts.bouncing.practice import optical_report
from scripts.continual.bounce_contact import candidates, minima


class Arm:
    sign = np.ones(5)

    def pose(self,q):
        q = np.atleast_2d(q)[0]
        return np.array([[q[0],0.,q[1],0.,0.,1.]])


def arcs(*,x=0.,z=0.,stereo=True,v=1.5):
    # Impact at .2 s, followed by a free flight and a second rebound.
    rows = []
    for t in np.arange(18)*.05:
        dt = (t-.2)%(2*v/9.81)
        h = v*dt-4.905*dt**2
        rows.append(dict(stamp=t,stereo=stereo,point=[x,0.,z+.026+h]))
    return rows


def encoders():
    return [dict(sampled=i/30,q=[0.]*6) for i in range(27)]


def test_repeated_with_observed_apex():
    rows = arcs()
    out = candidates(rows,encoders(),Arm())
    assert len(out)==2
    assert out[0].stamp == pytest.approx(.2)
    assert out[1].stamp == pytest.approx(.2+3/9.81)
    assert out[0].height == pytest.approx(.1147,abs=.001)
    assert not candidates(rows[:8],encoders(),Arm())
    assert not candidates(rows[:7]+rows[10:],encoders(),Arm())


@pytest.mark.parametrize("kwargs",[dict(x=.09),dict(z=-.09),dict(z=.1),dict(stereo=False)])
def test_away_from_face_or_missing_stereo(kwargs):
    rows = arcs(**kwargs)
    assert len(minima(rows))==2
    assert not candidates(rows,encoders(),Arm())


def test_rest_fall_small_bounces_and_missing_joint_data():
    e = encoders()
    rows = arcs()
    assert not candidates(rows,[],Arm())
    assert not candidates(rows,e[17:],Arm())
    assert not candidates(rows[:5],e,Arm())
    assert not candidates(arcs(v=.9),e,Arm())
    for r in rows:
        r["point"][2] = .026
    assert not candidates(rows,e,Arm())


def test_moving_face_measured_feedback_only():
    rows = arcs(x=.12,z=.04)
    e = encoders()
    for r in e:
        r["q"][:2] = [.12,.2*r["sampled"]]
        r["issued"] = [0.]*6
    out = candidates(rows,e,Arm())
    assert len(out)==1 and out[0].gap==pytest.approx(0.)
    with pytest.raises(ValueError,match="encoder"):
        candidates(rows,e[::-1],Arm())


def test_truth_pairing_uses_contact_once_and_excludes_unqualified():
    events = [dict(kind="contact",time=.2,index=1),dict(kind="bounce",time=.35,index=1,rise=.1),
              dict(kind="contact",time=.55,index=2)]
    assert match([(.71,.09),(.72,.105),(1.05,.11)],events)==dict(
        count=3,matched=1,time_error_ms=[10.],rise_error_mm=[10.])


def test_report_excludes_unpaired_final_captures():
    rows = arcs()
    e = encoders()
    for r in rows:
        r["sampled"] = e[round(30*r["stamp"])]["sampled"]
    record = dict(start=0.,samples=rows,exchanges=e[:12],roll=0.)
    assert optical_report(record,Arm())["candidates"]==0
    record["terminal_feedback"] = e[12]
    assert optical_report(record,Arm())==dict(candidates=1,contact_ms=[200],
        rise_mm=[115],off_center_mm=[0],plane_error_mm=[0])
