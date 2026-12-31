import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import first_rise142 as optics, first_rise142_drive as drive
from scripts.continual import first_rise142_relay as relay, first_rise142_opportunity as probe
from scripts.continual import first_rise142_verify as verifier
from scripts.continual.first_rise142_panel import screen, stage, FULL, TIMING, PROFILE, room
from scripts.continual.first_rise142_screen import train, direct


def signal(now=.269):
    cue = relay.source.feedback.Cue(now-.012,.096,-1.1,.033,.008,.01)
    return SimpleNamespace(time=now,frames=(),blade=(150.,280.,72.)),cue


def descending():
    obs,cue = signal()
    gate = optics.Inhibit("descent")
    gate.evidence.track.recent = cue.stamp
    return gate,obs,cue


def test_permission_does_not_latch_a_rejected_or_stale_event():
    gate,obs,cue = descending()
    assert not gate.observe(obs,cue,True,False)
    assert gate.first is None
    assert not gate.observe(obs,cue,False,True)
    assert gate.first is None
    assert gate.observe(obs,cue,True,True)
    assert not gate.observe(obs,cue,True,True)
    assert gate.first[:2]==[obs.time,"descent"]


def test_no_side_only_or_unverified_inputs():
    gate,obs,cue = descending()
    gate.evidence.track.recent = None
    assert not gate.observe(obs,cue,True,True)
    assert gate.evidence.side==obs.time and gate.evidence.down is None
    with pytest.raises(ValueError):
        gate.observe(obs,cue,True,1)
    with pytest.raises(ValueError):
        optics.Inhibit("oracle")
    with pytest.raises(ValueError):
        relay.Input("oracle",[])


def test_interlock_edge_and_absent_permission():
    assert stage.interlock(stage.PRIOR)(0.)
    for delay in stage.TIMES[2:]:
        check = stage.interlock(delay)
        origin = delay+7/30.
        assert check(origin) and not check(origin-1.e-6)
    assert not stage.interlock(None)(1.e6)
    with pytest.raises(ValueError):
        stage.interlock(.121)


def test_inhibited_drops_issue_nothing():
    data = json.load(gzip.open(stage.ARCHIVE))
    for rows in data["results"].values():
        assert len(rows)==64
        for row in rows:
            assert not row["active"] and row["power"]==0
            assert not any(r["wrote"] or any(r["request"]) for r in row["record"]["exchanges"])


def test_recurrent_readout_finite_and_predecessor_identity():
    for bad in ([], [np.inf]*84, [0.]*83):
        with pytest.raises(ValueError):
            drive.Skill(bad)
    rng = np.random.default_rng(142)
    w = rng.normal(size=48)
    old = drive.previous.Skill(w).start()
    actor = drive.Skill([*w,*([0.]*36)]).start()
    for j in range(8):
        sample = [.056,-.5,.005,.033*j,True,*rng.normal(size=(4,3))]
        assert actor.read(*sample)==old.read(*sample)
    assert any(actor.hidden)
    assert actor.memory.save()==old.memory.save()


def test_motor_uses_time_differences_only():
    w = np.random.default_rng(2142).normal(size=84)
    a,b = [drive.Skill(w).start() for _ in range(2)]
    for j in range(7):
        t = .03125*j
        state = [True,[j,0,-j],[2,1,3],[0,1,-1],[0,1,1]]
        assert a.read(.10,-.6,.002*j,t,*state)==b.read(.10,-.6,.002*j,t+10.,*state)
        assert a.memory.save()==b.memory.save()


def test_qualification_and_disjoint_practice():
    assert train.SEED+train.SCHEDULE[-1] < verifier.panel.SEED
    assert verifier.panel.SEED+16 < train.SEED+600
    assert train.SEED+612 < screen.SEED-1
    assert screen.SEED+screen.BATCH < direct.SEED-2
    assert PROFILE==(8,4)
    with np.load(train.FIT,allow_pickle=False) as f:
        assert len(f["history"])==512 and train.proceed(f["validation"][[0,-1]])
    with np.load(direct.FIT,allow_pickle=False) as f:
        assert len(f["history"])==96 and not direct.proceed(f["validation"])
    assert probe.probe()[0]==5


def test_timing_cannot_choose_weights():
    models = tuple(np.ones(84)*j for j in (1,2,3))
    for k in FULL:
        w,mode,cue,t,direct = verifier.panel.prescription(k,models)
        assert t==TIMING.get(k,-1.)
        if k in TIMING:
            assert cue=="linked" and mode=="carry"
            np.testing.assert_array_equal(w,models[2 if direct else 0])


def test_camera_stress_preserves_body_and_delivery():
    field,cam,cfg = room("slow",0)
    same,earlier,law = room("ordinary",0)
    np.testing.assert_array_equal(field,same)
    np.testing.assert_array_equal(cfg[0]["law"],law[0]["law"])
    def pair(draw):
        c = draw(0)
        c = getattr(c,"camera",c)
        return getattr(c,"pair",c)._streams
    for x,y in zip(pair(cam),pair(earlier),strict=True):
        assert x.next==y.next
        np.testing.assert_allclose(y.offsets-x.offsets,1./30.)


def test_reissue_with_wrist_and_reset():
    rows,count,_ = verifier.read("higher",0,set())
    assert count["reads"]>0
    assert any(r["cue"] and r["cue"][1]=="wrist" for r in rows["carry"])
    assert rows["reset"][0]["idx"]==rows["carry"][0]["idx"]
    assert not any(r["updated"] for r in rows["reset"])


def test_positive_first_strokes_did_not_continue():
    data = json.load(gzip.open(stage.ROOT/"probe.json.gz"))["results"]
    for k,count in (("ordinary",10),("higher",2)):
        early = [r for r,e in data[k] if r["impacts"][0][1]>.05 and r["impacts"][0][2]>=.045]
        assert len(early)==count
        assert not any(r["power"] for r in early)


def test_no_overclaim_from_permission():
    for name in ("ordinary","higher"):
        data = json.loads((stage.ROOT/f"{name}.json").read_bytes())
        for key in ("at","after50","after100"):
            assert data["main_vs"][key]["identical"]==64
        assert data["main_vs"]["reset"]["power"]["2"]["gain"]==0
        assert data["main_vs"]["reset"]["power"]["2"]["loss"]==0
