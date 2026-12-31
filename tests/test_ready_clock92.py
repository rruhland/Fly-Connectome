"""The portable policy, clock boundary and simulated rollout have separate checks."""
from copy import deepcopy
from dataclasses import replace
import gzip
import json
import subprocess
import sys

import numpy as np
import pytest

from scripts.continual import ready_clock92 as clock,ready_clock92_field as field
from scripts.continual import ready_clock92_build as build,ready_clock92_panel as panel
from scripts.continual import ready_clock92_score as score

ROOT = panel.ROOT


@pytest.fixture(scope="module")
def model():
    return panel.settings()


@pytest.fixture(scope="module")
def room():
    return json.loads(gzip.decompress((ROOT/"proxy-0.json.gz").read_bytes()))["groups"]


def test_equivalent_physics_with_reversal():
    p,_,k = panel.source.app.setup("desk",0)
    world = field.Field(p[0])
    u = np.zeros((60,5))
    u[:14,1:4] = np.arange(14)[:,None]*2.
    u[14:35,1:4] = 26.-np.arange(21)[:,None]*2.
    u[35:] = u[34]
    fixed = field.rig.Court(p[0],k,(0,0,0),law=world.law)
    expected = fixed.advance(u[None],dense=True).reshape(1320,26)
    for j,cmd in enumerate(u):
        t = j/30.
        world.read(t)
        world.receive(t+.007602,cmd[1:4])
    np.testing.assert_array_equal(world.read(2.)[1][1:],expected)


def test_fractional_read_does_not_move_time():
    p,_,_ = panel.source.app.setup("desk",0)
    a,b = field.Field(p[0]),field.Field(p[0])
    a.read(.03012)
    a.receive(.03942,[8,6,8])
    b.read(.03012)
    b.receive(.03942,[8,6,8])
    with pytest.raises(ValueError):
        a.receive(.0398,[3,3,3])
    for t in (.030121,.0334,.0368,.03941):
        q,history = a.read(t)
        assert np.all(history[:,0]<=t+1.e-12)
        np.testing.assert_allclose(q,0.,atol=1.e-12)
    q,h = a.read(.13001)
    z,g = b.read(.13001)
    assert np.any(q)
    np.testing.assert_array_equal(q,z)
    np.testing.assert_array_equal(h,g)
    with pytest.raises(ValueError):
        a.read(.090)
    for ack,cmd in ((.181,[0]*3),(.138,[0,0,35]),(.138,[0,.01,0])):
        with pytest.raises(ValueError):
            a.receive(ack,cmd)


def test_waiting_schedule_uses_recent_finished_frames():
    stamps = [(i*.033,i*.033+.005) for i in range(5)]
    assert clock.arrival(.14,stamps)==pytest.approx(.036)
    assert clock.arrival(.14,stamps[:-1]) is None
    assert clock.arrival(.14,[*stamps[:-1],(.132,.142)]) is None
    assert clock.arrival(.21,stamps) is None
    assert clock.arrival(.14,[*stamps[:-1],(.103,.123)]) is None


def test_actor_cannot_see_labels(room,model,monkeypatch):
    src = deepcopy(room["ready"][0]["record"])
    calls = []
    original = clock.Actor.predict

    def inspect(self,obs,**kwargs):
        assert obs.since_activation is obs.limits is obs.home is obs.start is None
        assert all(f.point is None and f.processed<=obs.time and
                   (not f.wrist or f.wrist_processed<=obs.time) for f in obs.frames)
        calls.append(obs.time)
        return original(self,obs,**kwargs)

    monkeypatch.setattr(clock.Actor,"predict",inspect)
    ref = clock.replay(src,model,clock.Curve())
    k = next(i for i,mark in enumerate(src["marks"]) if mark[1] is not None)
    src["samples"][k]["point"] = [0.,0.,.075]
    src["summary"]["contact"] = 1234
    after = clock.replay(src,model,clock.Curve())
    assert len(calls)==2*len(src["exchanges"])
    assert ref.proposals==after.proposals and ref.memory==after.memory
    assert ref.attempt.steps[-1].receipt is None


def test_flagged_idle_gap_recovers_full_sequence(room,model):
    row = room["skip"][0]["record"]
    old = clock.policy.replay(row,model,clock.policy.Memory())
    now = clock.replay(row,model,clock.Curve())
    assert old.after.curve.count==0 and not any(p.enabled for p in old.proposals["carry"])
    assert now.gaps==now.memory.count==1
    panel.sim.verify(now)
    expected = clock.replay(room["roll"][0]["record"],model,clock.Curve())
    assert [p.change for p in now.proposals if p.enabled]==[p.change for p in expected.proposals if p.enabled]


@pytest.mark.parametrize("bad",("unflagged","active","repeated","camera","suffix"))
def test_reject_invented_status_and_wrong_clock(room,model,bad):
    row = deepcopy(room["skip"][0]["record"])
    gap = next(r for r in row["exchanges"] if r.get("idle_gap"))
    if bad=="unflagged":
        del gap["idle_gap"]
    if bad=="active":
        row["exchanges"][-1]["idle_gap"] = True
    if bad=="repeated":
        row["exchanges"][1]["sampled"] = row["exchanges"][0]["sampled"]
    if bad=="camera":
        row["table_processing"][0][1] = row["samples"][0]["sampled"]+.001
    if bad=="suffix":
        row["summary"]["captures"] += 1
    with pytest.raises(clock.reader.InvalidRecord):
        clock.replay(row,model,clock.Curve())


def test_interrupted_suffix_does_not_update(room,model):
    first = room["ready"][0]["record"]
    prior = clock.replay(first,model,clock.Curve()).memory
    assert prior.count==1
    blocked = room["ready"][4]["record"]
    r = clock.replay(blocked,model,prior)
    assert "interrupted or unknown ending" in r.reasons and r.memory==prior
    assert any(p.enabled for p in r.proposals)
    assert blocked["terminal_feedback"] is None
    altered = deepcopy(first)
    altered["substitutions"] = [dict(sampled=altered["terminal_feedback"]["sampled"],axes=[1],estimates=[.1])]
    sub = clock.replay(altered,model,prior)
    assert "encoder substitution" in sub.reasons and sub.memory==prior
    late = deepcopy(first)
    late["terminal_feedback"] = None
    late["exchanges"][-1]["late"] = True
    result = clock.replay(late,model,prior)
    assert "late acknowledgment" in result.reasons and result.memory==prior


def test_relay_interruption_rejects_lesson(room,model):
    d = deepcopy(next(r["record"] for r in room["ready"] if not r["reasons"]
                      and any(v.get("retained") for v in r["record"]["exchanges"][:-1])))
    rows = d["exchanges"]
    i = next(i for i,r in enumerate(rows[:-1]) if r.get("retained"))
    d["wrist_relay"]["holds"] = [rows[i]["sampled"]]
    d["wrist_relay"]["resumed"] = [rows[i+1]["sampled"]]
    row = clock.replay(d,model,clock.Curve())
    assert "interrupted exchange" in row.reasons and not row.memory.count


def test_disagreement_only_after_receipt(room,model):
    steps = clock.reader.parse(room["ready"][0]["record"]).steps
    left,right = clock.Actor(model,clock.Curve()),clock.Actor(model,clock.Curve())
    for step in steps:
        obs = clock.public(step.observation)
        l,r = left.predict(obs),right.predict(obs)
        assert l==r
        if l.enabled and any(l.change):
            with pytest.raises(ValueError):
                left.predict(obs)
            right.accept(replace(step.receipt,issued=obs.ref))
            left.accept(step.receipt)
            assert left.rate!=right.rate and right.rate==(0,0,0)
            break
        left.accept(step.receipt)
        right.accept(step.receipt)
    else:
        pytest.fail("No changed issue")


def test_responsive_sensor_prefix(room,model):
    params,camera,_ = panel.source.play.practice.prepare("proxy-same",0)
    result,curve = panel.sim.play(params[0],camera(0),"ready",0,model,clock.Curve())
    assert curve.count==1 and result["record"]==room["ready"][0]["record"]
    assert len(score.check(params[0],result))==result["markers"]
    assert result["tail"] and all(f[1]>=result["until"] for f in result["tail"])


def test_standalone_regression():
    _,_,payload = build.archive()
    assert (ROOT/build.APP).read_bytes()==payload
    demo,review = build.isolated(payload)
    assert demo==json.loads((ROOT/"demo.json").read_bytes())
    assert review==json.loads((ROOT/"review.json").read_bytes())


def test_local_failure_is_private(tmp_path):
    here = (ROOT/build.APP).resolve()
    name = "private58.json"
    (tmp_path/name).write_bytes(build.EXAMPLES[0].read_bytes())
    cmd = [sys.executable,"-I","-S","-B",str(here),"review",name,name]
    p = subprocess.run(cmd,cwd=tmp_path,capture_output=True)
    assert p.returncode and b"Record 2" in p.stderr and name.encode() not in p.stderr and not p.stdout
    assert [f.name for f in tmp_path.iterdir()]==[name]


def test_supported_controls_end_before_issue(model):
    d = json.loads(gzip.decompress((ROOT/"mjpg-0.json.gz").read_bytes()))
    scenes = score.verify_scenes(d["scenes"],model)
    assert scenes["carry"]["false cue"]==8 and scenes["still"]["no cue"]==8
    assert scenes["simultaneous_free_start"]==7


def test_verified_idle_cannot_recover_shadow_after_activation(room,model):
    actor = clock.Actor(model,clock.Curve())
    for step in clock.reader.parse(room["ready"][0]["record"]).steps:
        obs = clock.public(step.observation)
        proposal = actor.predict(obs)
        if proposal.enabled:
            actor.accept(clock.reader.Receipt(obs.ref,obs.time+.004,False,False,False,False,True))
            fake = replace(obs,time=obs.time+.066,frames=())
            rejected = actor.predict(fake,idle_gap=True)
            assert rejected.ended and not rejected.enabled
            break
        actor.accept(step.receipt)
    else:
        pytest.fail("No proposal")


def test_snapshot_cut_respects_status_start(room,model):
    from scripts.continual import ready_clock92_snapshot as snapshot
    p,view,_ = panel.source.play.practice.prepare("proxy-same",0)
    early,_ = snapshot.early(p[0],view(0),0,model,clock.Curve())
    assert snapshot.count([early])["side_during"]==snapshot.count([early])["wrist_during"]==0
    assert snapshot.count([room["ready"][0]])["side_during"]>0
