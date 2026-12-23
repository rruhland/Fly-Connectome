"""Offline checks for the lower edge and motion above a held ball."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.exposure_score import expose
from scripts.bouncing.front_score import Comparison
from scripts.continual.bounce_edge import Edge, edge, jump
from scripts.continual.bounce_scene import IDENTITY


def sequence(*,motion=-10,blur=True,color=True,mode="relative",record=None):
    frames = DeskFrames([390,380,76],0.)
    frames.use_pause()
    if record is not None:
        frames.restore_context(record)
    elif mode=="relative":
        frames.use_edge()
    else:
        frames.track = frames.carry = Edge(frames.track.blade,timing=frames.wrist_times,mode=mode)
    detector = frames.track
    patch = np.random.default_rng(2718).integers(15,190,(65,81),dtype=np.uint8)
    for i in range(1,13):
        t = i*.05
        fall = i==12
        row = dict(stamp=t,mode="auto",fast=False,blade=[390,380],transform=IDENTITY,
                   ball=[390,168 if fall else 160,20])
        if record is None:
            image = np.full((480,640,3),140,np.uint8)
            off = motion if fall else 0
            image[85+off:150+off,350:431] = patch[:,:,None]
            streak = range(17) if blur else (8,)
            centers = [[390,160+y] for y in (streak if fall else (0,))]
            expose(image,centers,20,np.array([22.,122.,230.]))
            row["gray"] = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            if color:
                row["edge_color"] = image
        data = dict(table=[row],arm=[dict(row,ball=[320,120,23])])
        for stamp,_,face,_,pair in frames.take(data,t):
            point = frames.point(stamp,face,pair,np.zeros(3))
        if not fall:
            assert not detector.released
    detector.verify()
    assert detector.color is detector.current is detector.frame is None
    saved = {}
    frames.save_context(saved)
    return detector,point,saved


def test_retreat_and_blur_supplement_steady_hold():
    d,p,_ = sequence()
    assert d.released and d.cue=="edge"
    assert p[2]==pytest.approx(.186)
    assert d.edges[0]["shift"]==-6
    assert d.edges[0]["width"]>.4
    assert not sequence(mode="retreat",motion=0)[0].released
    assert not sequence(motion=8)[0].released
    assert not sequence(blur=False)[0].released
    assert not sequence(color=False)[0].released


def test_only_scalar_edge_history_replays():
    _,_,saved = sequence()
    history = json.loads(json.dumps(saved))
    assert set(history)=={"context","separation","edge1","ignored_jumps","edge_enabled"}
    assert sequence(record=history)[0].cue=="edge"
    with pytest.raises(ValueError,match="jump history"):
        sequence(record=dict(history,ignored_jumps=[.6]))
    with pytest.raises(ValueError,match="Invalid edge history"):
        sequence(record=dict(history,edge_enabled=False))
    row = history["edge1"][0]
    row["fixed"] += .01
    with pytest.raises(ValueError,match="release context"):
        sequence(record=history)
    row["fixed"] -= .01
    row["down"] += .01
    with pytest.raises(ValueError,match="held position"):
        sequence(record=history)
    row["width"] = np.nan
    with pytest.raises(ValueError,match="Invalid edge"):
        sequence(record=history)


def test_edge_ignores_clipped_flat_or_unregistered_patches():
    im = np.full((180,160,3),113,np.uint8)
    assert edge(im,IDENTITY,60,100,20) is None
    im[:120,35:100] = [0,85,219]
    assert edge(im,IDENTITY,60,100,20) is not None
    assert edge(im,IDENTITY,60,150,20) is None
    assert edge(im,None,60,100,20) is None
    assert edge(im,np.zeros((3,3)),60,100,20) is None
    assert edge(im[:,:,1],IDENTITY,60,100,20) is None


def test_keep_corroborated_motion_and_long_gaps():
    wrist = [320,120,23]
    rest = (1.,390,160,20,380,wrist)
    far = [396,280,20]
    assert jump(1.05,rest,far,wrist)
    assert jump(1.05,rest,far,None)
    assert not jump(1.05,rest,far,[320,200,23])
    assert not jump(1.10,rest,far,wrist)
    assert not jump(1.05,rest,[390,197,20],wrist)
    assert jump(1.05,rest,[396,280,14],[320,200,23])


@pytest.mark.parametrize("enabled",[False,True])
def test_ignore_lower_distractor_then_find_actual_fall(enabled):
    d = Edge([390,380,76],enabled=enabled)
    def observe(t,y,r=20,w=120):
        return d.observe(t,[390,y,r],[320,w,23],[390,380])
    for i in range(10):
        observe(.05*i,160)
    assert observe(.50,292,14) is None
    assert d.skipped==[.50] and not d.released
    observe(.55,160)
    observe(.60,180,w=144)
    assert d.released and d.cue=="table"
    observe(.65,296,14)
    assert d.skipped==[.50]


def test_same_policy_separate_response_banks():
    c = Comparison("weak")
    c.previous.update(prior="old",relative="new")
    for role,old in (("prior","old"),("relative","new")):
        calls = []
        trial = SimpleNamespace(lift_range=True,follow=True,window=True,
                                use_window=calls.append,use_unload=lambda **kw:calls.append(kw))
        c.configure(trial,role)
        assert calls==[old,dict(rebound=True,reuse=True)]


def test_rendered_color_survives_initial_placement():
    from scripts.bouncing.arrival_score import jittered
    from scripts.bouncing.camera_timing import replay
    from scripts.bouncing.exposure_score import Exposure
    from scripts.bouncing.sluggish_score import wrist_drives
    body = wrist_drives({20})["closest_20"]
    cam = Exposure(body,np.random.default_rng(55),wrist_blur=True)
    replay(cam,jittered(20,800))
    Comparison("weak").placement(cam,"relative")
    world = SimpleNamespace(ball=np.array([0.,0.,.22]),v=np.zeros(3),blade=np.zeros(3),events=[])
    for i in range(40):
        cam.capture(i/300.,world)
    assert len(cam.rows["table"])>=2
    for row in cam.rows["table"]:
        np.testing.assert_array_equal(cv2.cvtColor(row["edge_color"],cv2.COLOR_BGR2GRAY),row["gray"])
