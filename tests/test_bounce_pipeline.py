from dataclasses import replace

import numpy as np
import pytest

from scripts.bouncing.bridge import JOINTS
from scripts.bouncing.sandbox_demo import SANDBOX,fake
from scripts.continual.bounce_pipeline import retain_profile,validate_retained


@pytest.fixture
def held():
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    f,cart,settings = fake()
    settings = replace(settings,speed_degrees=100,output_limit=400)
    raw = f.holding_targets.copy()
    raw["wrist_flex"] += 19
    f.bus.blocked = True
    f.stream_policy_pose(raw,settings,verify=True)
    actual = f.holding_status()
    assert actual["wrist_flex"]!=raw["wrist_flex"]
    anchor = cart.q_from_raw(raw)
    previous = dict(wrote=True,issued=list(anchor),late=False,
                    output_caps_raw=[400,400,400,400,400,150])
    return f,settings,raw,anchor,previous,JOINTS


def test_unchanged_native_profile_keeps_moving_with_fresh_verification(held,monkeypatch):
    f,_,_,anchor,previous,_ = held
    count = len(f.bus.motion_log)
    reads = []
    original = f.bus.sync_read
    def log(name,**kw):
        reads.append(name)
        return original(name,**kw)
    monkeypatch.setattr(f.bus,"sync_read",log)
    kept = dict(previous,ref=anchor,retained=True,wrote=False)
    for i in range(2):
        f.bus.values["Present_Position"]["wrist_flex"] += 1
        f.holding_status()
        assert retain_profile(*held[:4],previous if not i else kept,JOINTS)
        for name in ("Present_Position","Torque_Limit","Goal_Position","Goal_Speed","Acceleration"):
            assert reads.count(name)==i+1
    assert len(f.bus.motion_log)==count
    validate_retained([previous,kept,kept])


def test_no_reuse_on_new_goal_changed_settings_or_idle_transition(held):
    f,settings,raw,anchor,prev,joints = held
    changed = dict(raw,wrist_flex=raw["wrist_flex"]+1)
    assert not retain_profile(f,settings,changed,anchor,prev,joints)
    assert not retain_profile(f,replace(settings,speed_degrees=70),raw,anchor,prev,joints)
    assert not retain_profile(f,settings,raw,anchor,dict(prev,wrote=False),joints)
    assert not retain_profile(f,settings,raw,anchor,dict(prev,late=True),joints)
    assert not retain_profile(f,settings,raw,anchor,dict(prev,issued=[0]*6),joints)


@pytest.mark.parametrize("name",["Goal_Position","Torque_Limit"])
def test_changed_bus_state_does_not_count_as_retained(held,name):
    f = held[0]
    f.bus.values[name]["wrist_flex"] -= 1
    f.holding_status()
    assert not retain_profile(*held)


@pytest.mark.parametrize("name",["Acceleration","Goal_Speed","calibration"])
def test_profile_mismatch_never_retargets(held,name):
    f = held[0]
    count = len(f.bus.motion_log)
    if name=="calibration":
        f.bus.is_calibrated = False
    else:
        f.bus.values[name]["wrist_roll"] -= 1
    with pytest.raises(RuntimeError,match=name):
        retain_profile(*held)
    assert len(f.bus.motion_log)==count


def test_replay_rejects_fabricated_retention():
    goal = [0]*6
    row = dict(wrote=True,issued=goal,output_caps_raw=[400]*5+[150])
    kept = dict(row,wrote=False,retained=True,ref=goal)
    for rows in ([kept],[row,dict(kept,wrote=True)],[row,dict(kept,issued=[1]*6)],
                  [row,dict(kept,output_caps_raw=[150]*6)],[dict(row,wrote=False),kept]):
        with pytest.raises(ValueError,match="Invalid retained"):
            validate_retained(rows)
    with pytest.raises(ValueError,match="sensing or decision"):
        validate_retained([dict(row,sampled=1.,sensed=1.1,chosen=1.05,before_write=1.13)])


def test_pipeline_uses_trigger_frame_and_excludes_overlapping_status_read():
    from scripts.bouncing.pipeline_audit import exchanges,waiting
    row = dict(start=1.,sampled=1.01,sensed=1.012,chosen=1.013,before_write=1.014,
               ack=1.020,wrote=True)
    data = dict(active=1.01,exchanges=[row],summary={},
                table_processing=[[.95,.956,True],[.999,1.006,True],[1.009,1.015,True]],
                samples=[dict(stamp=t,sampled=1.01) for t in (.95,.999,1.009)])
    source,times,counts = exchanges(data)
    assert source=="native" and counts["writes"]==1
    assert times["encoder_status"]==pytest.approx([10.])
    assert times["processed_to_feedback"]==pytest.approx([4.])
    assert times["table_stamp_to_ack"]==pytest.approx([21.])
    assert times["observe"]==pytest.approx([2.])
    assert times["choose"]==pytest.approx([1.])
    assert times["convert"]==pytest.approx([1.])
    lost = waiting(dict(locks=[[1.01,True],[1.1,False]],rows=[
        dict(sampled=t,marks=[None,None,[1,2,3]]) for t in (1.,1.01,1.05,1.10)]))
    assert lost["locked"]==lost["max_blank_run"]==lost["wrist_only"]==2


def test_session_keeps_sensing_and_acknowledging_during_coast():
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    from scripts.bouncing.encounter import Observer
    from scripts.bouncing.sandbox_stream import Session
    f,cart,settings = fake()
    clock = [0.]
    f.stream_policy_pose(f.holding_targets.copy(),settings,verify=True)
    f.bus.blocked = True
    n = len(f.bus.motion_log)
    stream = Session(f,cart,settings,clock=lambda:clock[0],idle_readback=True)
    stream.retain_profiles = True
    learner = Observer(np.full(5,np.deg2rad(2.5)))
    learner.active = None
    for i,request in enumerate((0.,0.,-.7,0.,.0001,-.25)):
        clock[0] = i/30
        if i==1:
            learner.active = clock[0]
        if i in (3,4):
            f.bus.values["Present_Position"]["wrist_flex"] -= 1
        def choose(q,ref):
            return [0.,0.,0.,request,0.]
        row = stream.cycle(learner,choose,deadline=clock[0]+.05)
        assert row["wrote"]==(i in (1,2,5))
        assert row.get("retained",False)==(i in (3,4))
        assert row["sampled"]<=row["sensed"]<=row["chosen"]<=row["before_write"]<=row["ack"]
        np.testing.assert_array_equal(learner.last,row["issued"][:5])
    validate_retained(stream.log)
    assert len(f.bus.motion_log)==n+3
    assert stream.log[3]["q"]!=stream.log[4]["q"]
    assert stream.log[3]["issued"]==stream.log[4]["issued"]
    assert stream.log[3]["output_caps_raw"]==stream.log[4]["output_caps_raw"]


def test_short_wait_gap_keeps_only_stationary_verified_targets():
    from scripts.continual.bounce_pipeline import idle_interval
    ref = [0.]*6
    row = dict(wrote=False,sampled=1.,issued=ref,ref=ref,request=[0.]*5)
    assert idle_interval(row,ref,1.067)
    assert not idle_interval(row,ref,1.10)
    assert not idle_interval(row,[1.]*6,1.067)
    for extra in (dict(wrote=True),dict(retained=True),dict(late=True),dict(request=[.1]*5)):
        assert not idle_interval(dict(row,**extra),ref,1.067)
