"""Regression checks on offline optical evidence and simulated receipts only."""
from dataclasses import asdict
import gzip
import json

import numpy as np
import pytest

from scripts.continual import field_proof129 as image, field_proof129_dual as dual
from scripts.continual import field_proof129_play as play, field_proof129_size as size
from scripts.continual import field_proof129_audit as audit

Image = image.release_optics.Image


def mock_side():
    held = np.full((480,640,3),150,np.uint8)
    current = held.copy()
    y,x=np.ogrid[:480,:640]
    held[(x-320)**2+(y-110)**2<=20**2] = [14,125,240]
    current[(x-320)**2+(y-160)**2<=20**2] = [14,125,240]
    return Image(.01,.015,held),Image(.21,.215,current)


def frame(t,r):
    return play.reader.Frame(t,t+.005,(320.,350.),(320.,r,20.),None,None,None,False,None)


def test_detect_new_occupancy():
    old,new=mock_side()
    def check():
        return image.measure(old,new,(320.,110.,20.),(320.,160.,20.))
    assert check().passes()
    new.bgr[154:174,348:365] = [70,112,168]
    assert not check().passes()
    # Occupancy and color are appearance checks. Invisible support can pass.
    new.bgr[154:174,348:365] = 150
    assert check().passes()
    assert image.measure(old,new,(320.,110.,20.),(320.,468.,20.)) is None


def test_evidence_requires_matching_public_frame():
    old,new=mock_side()
    history=image.isolation119.History(False)
    with pytest.raises(ValueError):
        history.add(.02,(),(old,))
    with pytest.raises(ValueError):
        history.add(.011,(frame(.01,110.),),(old,))
    history.add(.02,(frame(.01,110.),),(old,))
    assert image.compare(history,new.stamp,(320.,110.,20.)) is None
    history.add(.22,(frame(.21,160.),),(new,))
    assert image.compare(history,new.stamp,(320.,110.,20.)).passes()
    with pytest.raises(ValueError):
        history.add(.23,(frame(.21,160.),),(new,))
    # Do not treat a side image as an already-rotated wrist image.
    with pytest.raises(ValueError):
        image.isolation119.History(True).add(.22,(frame(.21,160.),),(new,))


def test_side_and_wrist_and_flanks():
    mark=asdict(image.Footprint(1.,.8,1.,20.,0.,120.,0.))
    data=dict(side=mark,wrist=mark,flanks=[[.6,.4],None])
    assert dual.early(data)
    assert not dual.early(dict(data,flanks=[[0.,.4],[.4,0.]]))
    assert not dual.early(dict(data,wrist=None))
    assert not dual.early(dict(data,side=dict(mark,center=0.)))
    assert not dual.early(dict(data,wrist=dict(mark,outside=.16)))
    assert not dual.late(dict(side=None,wrist=None))
    with pytest.raises(ValueError):
        dual.Tracker("unknown")


def test_numerical_records_do_not_stand_in_for_missing_pixels():
    with gzip.open(play.base.ROOT/"mjpg-0.json.gz") as f:
        data = json.load(f)["groups"]["ready"][0]["record"]
    model = play.base.settings()
    memory = play.active.Curve()
    for mode,enabled in (("paired",True),("both",False),("late",False)):
        actor = dual.Actor(model,memory,mode)
        for event in play.reader.iter_events(data):
            if isinstance(event,play.reader.Observation):
                p=actor.predict(play.active.public(event))
                if event.active:
                    assert p.enabled==enabled
                    break
                assert not p.enabled
            elif isinstance(event,play.reader.Receipt):
                actor.accept(event)
        assert len(actor.tracker.checks)==1
        assert actor.tracker.checks[0]["side"] is None
        assert actor.tracker.checks[0]["wrist"] is None


def test_sensor_bias_is_causal_and_breaks_at_misses():
    e=size.Enlarge()
    x,y,r=320.,150.,20.
    face=(x,350.)
    assert e.radius(.03,face,(x,y,r))==20.
    assert e.radius(.061,face,(x,y+20.,r))==pytest.approx(20.+20.*.19632809816206584)
    assert e.radius(.092,face,None) is None
    assert e.radius(.123,face,(x,y+50.,r))==20.
    assert e.radius(.154,face,(x,y+20.,r))==20.
    assert e.radius(.34,face,(x,y+50.,r))==20.


def test_budget_is_per_decision_and_includes_refusals():
    assert play.charge("original","early")==0.
    assert play.charge("both","early")==play.charge("frozen","early")==.005
    assert play.charge("charged","early")==.005
    assert play.charge("slow","early")==.010
    assert play.charge("both","late")==.010
    for role in play.ROLES:
        assert play.charge(role,"wait")==play.charge(role,"active")==0.


def test_changed_optics_go_no_go():
    a,b=[play.pilot.load(k)["rows"] for k in ("varied","striped")]
    assert not audit.decide(a+b)["passed"]
    p=play.passage()
    assert p["passed"] and p["visible"]["cues"]==2
    assert p["hidden"]["cues"]==14
    assert p["free"]["before_first"]==16
    assert p["free"]["before_second"]==22
    assert p["by_scene"]["pilot"]["carry"]["cues"]==0


def test_verified_issue_and_interruption():
    groups=play.pilot.load("play-0")["groups"]
    assert groups["both"][0]["record"]==groups["frozen"][0]["record"]
    assert all(r["before"]==r["after"] for r in groups["frozen"])
    assert groups["both"][0]["after"]["count"]==1
    assert groups["both"][2]["record"]!=groups["frozen"][2]["record"]
    for j in (4,7):
        r=groups["both"][j]
        assert r["end"]=="Timing discontinuity" and r["before"]==r["after"]
    data=groups["both"][0]["record"]
    row=next(a for a in data["exchanges"] if a["wrote"])
    assert play.reader.parse(data).eligible
    row["ack"]=row["sampled"]
    with pytest.raises(play.reader.InvalidRecord):
        play.reader.parse(data)


def test_view_warns_about_supported_motion_and_has_no_external_assets():
    from pathlib import Path
    from scripts.continual import field_proof129_view as view
    template = Path(view.__file__).with_suffix(".html").read_text()
    assert "cannot confirm release or judge clearance" in template
    assert "2 of 48 visibly supported balls" in template
    assert "14 of 16 hidden supports" in template
    assert "default-src 'none'" in template
    assert " src=" not in template and " href=" not in template
    assert template.count("/* DATA */") == 1


def test_late_evidence_keeps_the_earlier_no_start_in_the_denominator():
    from scripts.continual import field_proof129_view as view
    groups = play.pilot.load("play-2")["groups"]
    absent, learned, reset = [groups[k][3] for k in ("charged", "both", "frozen")]
    assert absent["start"] is None and not absent["active"] and absent["power"] == 0
    assert learned["start"] == reset["start"]
    assert learned["power"] == 3 and reset["power"] == 2
    assert learned["turn"] and dual.late(learned["turn"])
    assert not any(dual.early(c) for c in learned["checks"])
    assert view.packets(dict(absent, hits=[], heights=[]))["ev"] is None
