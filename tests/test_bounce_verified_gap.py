"""A verified temperature outlier is a missing read, never a motor interval."""
import copy
import json

import numpy as np
import pytest

from scripts.bouncing.attempt import EndTrial
from scripts.bouncing.control_score import build
from scripts.bouncing.desk_score import HOME,start
from scripts.bouncing.learner import CL694
from scripts.bouncing.practice import replay_record,save
from scripts.bouncing.sandbox_demo import SANDBOX
from scripts.continual.bounce_equilibrium import Equilibrium


@pytest.fixture(scope="module")
def model():
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    return CL694()


@pytest.fixture
def rig(model):
    clock = [0.]
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    trial = start(model,arm,HOME,"pan",True,[390.,380.,76.],clock)
    trial.frames.use_pause()
    trial.frames.use_edge(enabled=True,grip=True,reactive=True)
    trial.use_relay(reactive=True,continuous=True)
    trial.start_stroke()
    trial.pitch_weight = 0.
    trial.follow_rise()
    trial.use_follow_through()
    trial.equilibrium = Equilibrium(translate=False,trim=True)
    trial.compare_lift()
    trial.use_window()
    trial.use_unload(rebound=True,reuse=True,ascent=True)
    trial.use_strong_wrist(profile="measured2")
    trial.use_damping(smooth=True)
    trial.use_rise_drive(unload=True)
    session = trial.session
    session.retain_profiles = session.flexible_wait = True
    session.interrupted = lambda:False
    owner = session.follower
    read = owner.holding_status
    fault = [None]
    def status():
        actual = read()
        clock[0] += .043 if fault[0] else .010
        if fault[0]:
            owner.last_health["temperature_verification"] = {
                "wrist_roll":dict(outcome=fault[0],confirmations_c=[25]*3)}
        return actual
    owner.holding_status = status
    def exchange(y,issue=None,delay=1/30):
        fault[0] = issue
        clock[0] += delay
        begin = clock[0]
        def frames(stamp):
            mark = dict(stamp=stamp-.005,mode="auto",fast=True,blade=[390,380],
                        shape=np.diag([76**2,20**2]),ball=[390,y,20])
            return {"table":[mark],"arm":[mark]}
        result = trial.cycle(frames,begin+.050)
        if result is not None:
            clock[0] = begin
        return result
    for y in [154]*12+[180,215,250,290]:
        exchange(y)
    assert trial.can_resume_verified()
    return trial,exchange


def test_no_ack_or_training_across_gap_and_deterministic_replay(rig,model,tmp_path):
    trial,exchange = rig
    session = trial.session
    n = len(session.log)
    updates = trial.drop.learner.model.n
    writes = len(session.follower.bus.motion_log)
    assert exchange(315,"verified_outlier") is None
    assert len(session.log)==n and trial.drop.learner.model.n==updates
    row = exchange(340,delay=.009)
    assert len(session.log)==n+1 and row["retained"] and not row["wrote"]
    assert len(session.follower.bus.motion_log)==writes
    assert trial.drop.learner.model.n==updates and len(trial.drop.learner.history)==1
    assert row["verified_gap"]["joint"]=="wrist_roll"
    for y in (314,288,265):
        exchange(y)
    assert trial.reacquire.resumed and trial.drop.learner.model.n>updates
    record = json.loads(save(trial,"Hold",demo=True,root=tmp_path).read_bytes())
    replay_record(model,copy.deepcopy(record))
    from scripts.bouncing.flow_audit import compare
    from scripts.bouncing.influence import compare as influence
    result = compare(model,copy.deepcopy(record),controls=True)
    assert result["holds"] and "height_feedback" not in result
    assert influence(model,copy.deepcopy(record),"start")["active"]>0
    for key,value in (("checks",2),("outcome","unconfirmed"),("sampled",0.)):
        bad = copy.deepcopy(record)
        bad["exchanges"][n]["verified_gap"][key] = value
        with pytest.raises(ValueError,match="verified gap"):
            replay_record(model,bad)


def test_unknown_ends_attempt(rig):
    trial,exchange = rig
    with pytest.raises(EndTrial,match="Timing discontinuity"):
        exchange(312,"unknown")
    assert trial.session.stopped


def test_second_verified_stall_ends_attempt(rig):
    trial,exchange = rig
    assert exchange(314,"verified_outlier") is None
    exchange(340,delay=.009)
    for y in (314,288,265):
        exchange(y)
    assert trial.reacquire.resumed
    with pytest.raises(EndTrial,match="Timing discontinuity"):
        exchange(240,"verified_outlier")
    assert trial.session.stopped


def test_aborted_recheck_keeps_prior_acknowledged_replay(rig,tmp_path,model):
    trial,exchange = rig
    assert exchange(314,"verified_outlier") is None
    trial.session.follower.bus.values["Goal_Speed"]["elbow_flex"] -= 1
    with pytest.raises(RuntimeError,match="Goal_Speed"):
        exchange(340,delay=.009)
    record = json.loads(save(trial,"Hold",demo=True,root=tmp_path).read_bytes())
    assert record["terminal_feedback"] is None
    assert replay_record(model,record)["uncommitted_captures"]==1


@pytest.mark.parametrize("issue",["goal","cap","repeat","stop"])
def test_recheck_is_mandatory_before_continuation(rig,issue):
    trial,exchange = rig
    session = trial.session
    assert exchange(314,"verified_outlier") is None
    owner = session.follower
    if issue=="stop":
        session.interrupted = lambda:True
        assert exchange(320,delay=.009) is None
        assert trial.verified_restart is None
        return
    if issue!="repeat":
        register = "Goal_Position" if issue=="goal" else "Torque_Limit"
        owner.bus.values[register]["elbow_flex"] -= 1
    with pytest.raises(RuntimeError,match="Fresh feedback"):
        exchange(320,"verified_outlier" if issue=="repeat" else None,delay=.009)
    assert session.stopped and trial.verified_restart is None
