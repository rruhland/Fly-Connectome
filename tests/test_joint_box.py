import json
import subprocess

import pytest

from scripts.continual import exit_forecast as view,exit_memory as adapt,exit_transfer as testbed
from scripts.continual import flight_margin as margin


def test_projection_compensates_for_one_limit_and_respects_both_sides():
    values = json.loads(subprocess.check_output(['node','-e',"""
      const {project,bounds}=require('./scripts/continual/joint_box.cjs');
      const box=[[-1,1],[-1,1],[-1,1]],cov=[[1,.5,0],[.5,1,0],[0,0,1]];
      console.log(JSON.stringify([project([2,0,0],cov,box),project([-2,2,-2],cov,box),
           project([.1,-.1,0],cov,box),bounds([0,0,0],[0,0,0])]));
    """],text=True))
    assert values[0]==pytest.approx([1,-.5,0])
    assert values[1]==[-1,1,-1]
    assert values[2]==pytest.approx([.1,-.1,0])
    assert values[3]==[[-8*margin.lin.STEP,8*margin.lin.STEP]]*3


def test_margin_and_contact_boundaries():
    assert margin.floor(2.,.7)==50
    assert margin.floor(.4,.6)>margin.floor(.4,.8)>50
    assert not margin.hit(dict(speed=.05,rise=.045))
    assert margin.hit(dict(speed=.051,rise=.045))
    assert margin.select([dict(readout=None)],2) is None


def arc(tilt=.13):
    return [view.track.Mark(i*30,i*30,g,g*tilt+.15*i-.21*max(0,i-6))
            for i,g in enumerate([8,4,2,3,4,3,2,3,4,5])]


def test_current_arc_disentangles_apparent_motion_before_learning():
    for tilt in (.15,-.15):
        lesson = adapt.measure(arc(tilt))
        assert lesson['speed']==pytest.approx(-.04)
        assert lesson['slope']==pytest.approx(tilt)
        assert lesson['read']==270
    assert adapt.measure(arc()[:-1]) is None
    assert adapt.measure(arc()[:7]+arc()[9:]) is None


def test_streaming_history_predicts_before_it_observes_the_new_exit():
    h = view.History()
    t = view.Trial(h)
    for m in arc()[:-1]:
        t.observe(m)
    assert t.result['read']==120
    initial = t.result['pred'].copy()
    assert initial['online']==initial['initial']
    assert h.regression.n==0
    t.observe(arc()[-1])
    assert t.result['lesson']==pytest.approx(-.2)
    assert t.result['pred']==initial
    assert h.regression.n==1
    t.observe(arc()[-1])
    assert h.regression.n==1
    second = view.Trial(h)
    for m in arc():
        second.observe(m)
    assert second.result['n']==1
    assert second.result['pred']['initial']==pytest.approx(.5)
    assert second.result['pred']['online']==pytest.approx(.5-.2-initial['initial'])
    assert h.regression.n==2


def test_missing_or_out_of_order_camera_evidence():
    with pytest.raises(ValueError):
        list(view.replay([('a',arc()),('a',arc())]))
    with pytest.raises(ValueError):
        list(view.replay([('a',arc()[:3]+arc()[1:])]))
    rows = dict(view.replay([('a',arc()[:-1]),('b',[]),('c',arc())]))
    assert 'lesson' not in rows['a'] and rows['c']['n']==0


def test_online_feedback_and_first_only_have_matched_starts(monkeypatch):
    monkeypatch.setattr(adapt.old.old,'restore',lambda *args:.65)
    a,b = [adapt.Memory(role,0) for role in adapt.ROLES]
    for m in (a,b):
        assert m.correction()==0.
        m.learn(None)
        m.learn(dict(speed=.1))
        assert m.correction()==pytest.approx(-m.gain*.05)
        m.learn(dict(speed=-1.))
    assert a.correction()==4.
    assert b.correction()==pytest.approx(-b.gain*.05)


def test_fresh_flexible_mounts_and_restoration():
    keys = set()
    for g in range(4):
        rows = list(testbed.offers(g))
        assert len(rows)==9 and all(r[0][0]['flex'] for r in rows)
        values = [r[0][1] for r in rows]
        assert values[0]!=values[1] and values[1:5]==values[1:2]*4
        assert values[5:]==values[:1]*3+[None]
        keys.update(r[0][0]['seed'] for r in rows)
    assert len(keys)==36


def test_external_view_cancels_a_moving_paddle_using_image_data_only():
    from scripts.continual import fixed_exit as controller
    def sample(i,ball,face):
        t = .03*i
        return dict(ball=ball,face=face,gate=dict(verified=i>=0,read=t,stamp=t))
    history = [sample(i,[4.,2.,1.],[0.,0.]) for i in range(-5,0)]
    for i,m in enumerate(arc()):
        history.append(sample(i,[m.dx,-m.gap,1.],[-.15*i,0.]))
    assert controller.measurement(history)['speed']==pytest.approx(-.04)
    _,marks = adapt.camera.marks(dict(seed=0,detections=history))
    assert adapt.measure(marks)['speed']==pytest.approx(.06)
    assert controller.measurement(history[:-1]) is None
