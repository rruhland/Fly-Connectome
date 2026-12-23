import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.chord_audit import outline, predict
from scripts.bouncing.arc_score import Comparison
from scripts.bouncing.camera_timing import replay
from scripts.bouncing.exposure_score import Exposure
from scripts.bouncing.plate_score import BODIES
from scripts.bouncing.registration_audit import project
from scripts.continual.bounce_chord import coupling, estimate, fit, match, report, transverse_speed
from scripts.continual.bounce_plumb import drift


def synthetic():
    y = [120]*9+[140,180,240,302,246,203,198,211,241,295,230]
    rows,enc = [],[]
    for i,v in enumerate(y):
        t = i*.04
        x = 320.+max(i-12,0)*4.
        p = -.019*min(max(0,i-11),5)
        n = np.array([p,-np.sqrt(1.-p*p-.28**2),-.28])
        shape = 76**2*(np.eye(2)-np.outer(n[:2],n[:2]))
        rows.append((t,[x,v,20.],[320.,240.],shape))
        enc.append((t-.04,[0.,0.,0.,p,0.]))
    return rows,enc


def test_interpolate_only_between_nearby_encoders():
    clock = [(t,np.array([.2,t,t,t,-t])) for t in (.10,.14,.18,.31)]
    ok,q = match([.11,.16,.26,.39],clock)
    np.testing.assert_array_equal(ok,[False,True,False,False])
    np.testing.assert_allclose(q[1],[.36,-.12])
    assert match([.2],clock+clock) is None
    assert match([.2],clock[:1]) is None


@pytest.mark.parametrize("yaw",[-2.,-.6,.9,2.9])
def test_fit_direction_and_gain_despite_outliers(yaw):
    rng = np.random.default_rng(5)
    x = rng.uniform(-.07,.07,(40,2))
    axis = np.array([np.cos(yaw),np.sin(yaw)])
    y = predict(x,.8*axis)
    y[:3] += [.1,-.13]
    response = fit(x,y)
    np.testing.assert_allclose(response["axis"],axis,atol=.04)
    assert response["gain"]==pytest.approx(.8,abs=.04)
    assert fit(x,x*0.) is None
    assert fit(x*0.,y) is None
    assert fit(x[:2],y[:2]) is None


def test_long_chord_ignores_single_blurred_point_and_next_hit():
    rows,_ = synthetic()
    rows[12][1][0] += 10.
    assert abs(drift(rows,(0.,320.),.4)*3.-.1)>.05
    assert transverse_speed(rows,(0.,320.),.4)==pytest.approx(.1)
    rows[-1][1][0] -= 50.
    assert transverse_speed(rows,(0.,320.),.4)==pytest.approx(.1)
    assert transverse_speed(rows[:14],(0.,320.),.4) is None
    assert transverse_speed([(t,v,c,None) for t,v,c,_ in rows],(0.,320.),.4) is None


def test_pitch_and_roll_come_from_actual_motion():
    rows,enc = synthetic()
    response = coupling(rows,.4,[1.,0.,0.],enc)
    assert response["axis"][0]>.99
    assert response["gain"]==pytest.approx(1.,abs=.02)
    assert coupling(rows,.4,[1.,0.,0.],[(t,np.zeros(5)) for t,_ in enc]) is None
    estimate_both = estimate(rows,.4,enc)
    assert estimate_both["arc"]
    assert estimate_both["drift"]==pytest.approx(.1/3.)
    assert estimate_both["coupling"]["pairs"]>=3
    assert estimate(rows,None,enc) is None


def test_optional_archive_diagnostic_without_ball_or_outlines():
    rows,enc = synthetic()
    record = dict(active=.4,samples=[dict(stamp=t) for t,*_ in rows],
                  marks=[[c,x,None] for _,x,c,_ in rows],
                  exchanges=[dict(sampled=t,q=q) for t,q in enc])
    assert report(record) is None
    record["table_outlines"] = [[t,m.tolist()] for t,_,_,m in rows]
    before = json.dumps(record)
    out = report(record)
    assert before==json.dumps(record)
    assert out["reference"]=="descent" and out["transverse_mm_s"]==100
    assert out["response"]["pitch_roll"][0]>.99
    json.dumps(out,allow_nan=False)
    for m in record["marks"]:
        m[1] = None
    out = report(record)
    assert out["reference"]=="image" and out["transverse_mm_s"] is None
    assert out["response"]["gain"]>.98


def test_archive_diameters_and_angle_and_distractor():
    ellipse = [320.,240.,40.,160.,90.,1.,85.]
    row = [0.,[320.,240.],None,None,[[160.,100.,*ellipse[2:]],ellipse]]
    np.testing.assert_allclose(outline(row,4),[0.,-np.sqrt(1.-.25**2),-.25],atol=1.e-9)
    row[4].pop()
    assert outline(row,4) is None


def test_same_pinhole_projection_for_shutter_hand_and_turned_score():
    body = replace(BODIES["bright"],loss=0.)
    study = Comparison("aligned")
    s = study.fixture("combined",211400,0,body,None)
    w = SimpleNamespace(jac=np.zeros((3,5)),home=np.zeros(5),
                        pose=lambda q:(np.zeros(3),np.array([0.,0.,1.])),
                        v=np.zeros(3),ball=np.array([.04,0.,.15]),events=[])
    s.initialize(w)
    cam = Exposure(body,np.random.default_rng(7),wrist_blur=True,
                   background=np.zeros((480,640,3),np.uint8))
    replay(cam,(np.arange(360)/30.,)*2)
    study.vary_world(cam,"combined")
    assert cam.reference is not None
    study.placement(cam,"combined")
    cam.capture(0.,w)
    np.testing.assert_allclose(cam.history[-1],s.image(w.ball))
    cam.capture(.9,w)
    warp = study.rigs["combined"].warp
    assert warp is not None and not np.allclose(warp,np.eye(3))
    expected = project(warp,np.r_[s.image(w.ball),1.])
    np.testing.assert_allclose(cam.expected_center(np.array(cam.history)),expected)
