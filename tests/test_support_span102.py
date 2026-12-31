"""Physical interventions operate only on the simulator. Test public replay separately."""
import json
from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import support_span102 as study, support_span102_panel as panel
from scripts.continual import support_span102_overhang as short, support_span102_score as score
from scripts.continual import support_span102_angle as angle

rig = study.rig


def test_support_law():
    w,d,g = study.DESK
    for name,factor in (("original",1.),("partial",1/.7),("wide",2.5),("ideal",4.)):
        for exponent in (.0,.5):
            a,b,c = study.support(study.DESK,name,damping_exponent=exponent)
            assert (a*a+b*b)/(w*w+d*d)==pytest.approx(factor)
            assert b/d == pytest.approx(factor**exponent)
            assert c == g
    with pytest.raises(ValueError):
        study.Clock(.001,.002)


def test_original_and_rigid_match_existing_dense_motion():
    p,kernel,_,cfg = study.panel.source("shared",0)
    target = [-3,4,5]
    u = np.zeros((1,25,5))
    u[:,3:12,1:4] = np.array([-5,-4,-6])
    u[:,12:19,1:4] = np.array([3,6,4])
    for old,name in (("desk_pitch","original"),("rigid","rigid")):
        baseline = rig.Court(p[0],kernel,target,**dict(cfg,tool=old))
        lane = study.configure(p[0],study.support(study.DESK,name),study.Clock())
        with patch.object(rig,"library",study.library):
            current = rig.Court(lane,kernel,target,**cfg)
        np.testing.assert_array_equal(current.pre,baseline.pre)
        np.testing.assert_array_equal(current.advance(u,dense=True),baseline.advance(u,dense=True))


def test_delayed_actuator_and_public_acknowledgement_agree():
    p,kernel,_,cfg = study.panel.source("shared",1)
    clock = study.Clock(.011,.002,13)
    lane = study.configure(p[1],study.DESK,clock)
    target = [0,1,-1]
    with patch.object(rig,"library",study.library):
        arm = rig.Court(lane,kernel,target,**dict(cfg,delay=clock.delay))
    u = np.zeros((1,34,5))
    u[0,:,1:4] = np.rint(7.*np.sin(np.arange(34)[:,None]*.63))
    path = arm.advance(u,dense=True)
    all_targets = np.vstack((arm.prefix,u[0,:,1:4]+target))
    times = np.r_[np.full(len(arm.prefix),clock.delay),[clock.at(j) for j in range(34)]]
    cases = np.column_stack((np.zeros(len(times)),times,1./30.-times,all_targets))
    result = np.vstack([arm.pre[:,-1,2:5],path[0,:,-1,2:5]+arm.offset])
    np.testing.assert_allclose(result,rig.body.replay(cfg["law"],cases),rtol=0,atol=1.e-9)
    assert len(set(times[-17:])) == 17


def test_rigid_gripper_renderer_rotates_the_blade_only():
    lens = panel.Gripper(blade_gain=1.)
    n = np.array([.04,-.18,.97])
    n /= np.linalg.norm(n)
    p = np.array([.03,.02,.001])
    base = panel.camera.optics.Frame(None,p,panel.camera._rotation(n))
    before = lens.wrist(base)
    for h in (-.012,.012):
        a = np.arcsin(h/.22)
        shift = np.array([[h,.22*(np.cos(a)-1.),a,0.]])
        center,rot,_,_ = rig.blade.frame(p[None],n[None],shift)
        row = np.zeros(26)
        row[6:9],row[9:12],row[18] = center[0],rot[0,:,2],h
        altered = panel.camera.geometry(row)
        after = lens.wrist(altered)
        np.testing.assert_allclose(lens.face(altered),center[0],atol=1.e-12)
        np.testing.assert_allclose(after.eye,before.eye,atol=1.e-12)
        np.testing.assert_allclose(after.axes,before.axes,atol=1.e-12)


def test_overhang_offsets_preserve_ready_lens_locations():
    room = panel.installation(32)
    p,_,_ = panel.world(room,1,room["drops"][0],"original")
    def ready(role):
        lens,moved = short.slide(room,p,role)
        position,normal = study.play.stance.pose(moved[None])
        frame = panel.camera.optics.Frame(None,position[0],panel.camera._rotation(normal[0]))
        return np.stack([lens.table().eye+position[0],lens.wrist(frame).eye,
                         moved[115:118]+position[0],position[0]])
    start = ready("original")
    np.testing.assert_allclose(ready("fixed_drop")[:3],start[:3],atol=1.e-12)
    closer = ready("short")
    np.testing.assert_allclose(closer[:2],start[:2],atol=1.e-12)
    np.testing.assert_allclose(closer[2]-start[2],closer[3]-start[3],atol=1.e-12)
    assert np.linalg.norm(closer[3]-start[3]) == pytest.approx(.025)
    assert 1. < short.response() < 1.15


def test_short_hinge_uses_correct_lever_after_the_move():
    room = panel.installation(35)
    p,cfg,_ = panel.world(room,1,room["drops"][0],"original")
    _,p = short.slide(room,p,"short")
    k = study.play.practice.bank.prior.kernels()[0]
    with patch.object(rig,"library",short.library):
        tests = [rig.Court(x,k,[0]*3,**cfg) for x in (p,study.configure(
            p,(1.,1.,0.),study.Clock(*p[133:136])))]
    commands = np.zeros((1,25,5))
    commands[0,4:15,1:4] = [-5,-6,-5]
    a,b = [arm.advance(commands,dense=True).reshape(-1,26) for arm in tests]
    assert np.max(np.abs(a[:,18]))>.0001
    np.testing.assert_array_equal(a[:,1:6],b[:,1:6])
    angle = np.arcsin(a[:,18]/.195)
    shift = np.column_stack((a[:,18],.195*(np.cos(angle)-1.),angle,np.zeros(len(a))))
    center,rot,_,_ = rig.blade.frame(b[:,6:9],b[:,9:12],shift)
    np.testing.assert_allclose(a[:,6:9],center,atol=1.e-12)
    np.testing.assert_allclose(a[:,9:12],rot[:,:,2],atol=1.e-12)


def test_manifest_and_counterfactual_boundaries():
    d = score.load(panel.LOCK)
    other = score.load(short.LOCK)
    assert d["rooms"] == json.loads(json.dumps([panel.installation(i) for i in range(32)]))
    seeds = [drop["seed"] for room in d["rooms"]+other["rooms"] for drop in room["drops"]]
    assert len(seeds)==len(set(seeds)) and all(seed<91000000 for seed in seeds)
    for room in d["rooms"]:
        p,_,clock = panel.world(room,0,room["drops"][0],"original")
        wide,_,same = panel.world(room,0,room["drops"][0],"wide")
        assert same==clock
        np.testing.assert_array_equal(np.flatnonzero(p!=wide),[128,129])
        nonlinear,_,_ = panel.world(room,1,room["drops"][0],"original")
        np.testing.assert_array_equal(np.flatnonzero(p!=nonlinear),[142])
        for key,sign in (("minus",-1),("plus",1)):
            variant,_,_ = angle.angle_only(room,room["drops"][0],0,key)
            np.testing.assert_array_equal(np.flatnonzero(variant!=p),[108,121,122,123])
            assert variant[108]-p[108]==pytest.approx(np.deg2rad(sign))
        assert (p[109]-p[143])/(1.+p[143])==pytest.approx(room["e"])
        b = 2.*nonlinear[142]
        x = b*p[109]
        assert np.log1p(-x)+x == pytest.approx(np.log1p(b)-b)


def test_earned_rule_and_gains_preserve_failures():
    hit = [0.,.08,.02,.045]
    assert score.score([hit,hit,hit],.045)==2
    assert score.score([hit,hit,hit],.050)==0
    assert score.score([hit,[0.,.05,.02,.09],hit],.045)==0
    assert score.score([],.045)==0
    def group(v):
        return [dict(score=x,i=i//2,j=i%2) for i,x in enumerate(v)]
    assert score.delta(group([2,3,1,0]),group([1,0,2,0]))==dict(gain=2,lost=1,net=1,omit_best=-1)


def test_summary_recomputed_from_per_offer_events():
    summary = score.load(study.ROOT/"summary.json")
    manifest = score.load(panel.LOCK)
    for key in ("pilot","proxy","mjpg","overhang"):
        data = score.overhang() if key=="overhang" else score.analyze(key,manifest)
        assert json.loads(json.dumps(data)) == summary[key]
    assert score.diagnostics(manifest)==summary["angle"]
    assert score.checks(summary["proxy"],summary["mjpg"])==summary["checks"]
    assert summary["reads"] == (320+3840+96+768+768)*60
