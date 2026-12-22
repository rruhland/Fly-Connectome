"""Exercise the Sandbox native policy stream entirely on its in-memory bus."""
from pathlib import Path
import json
import sys
import time

import numpy as np

from scripts.continual.bounce_issued import Issued
from .bridge import BOUNCE_ACCELERATION
from .control_score import build
from .learner import CL694
from .sandbox_stream import Session

SANDBOX = Path(__file__).resolve().parents[3]/"SO-101-Sandbox"/"scripts"


def fake():
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        raise FileNotFoundError("Expected the SO-101-Sandbox test fixture beside this checkout")
    sys.path.insert(0,str(SANDBOX))
    from follower_bridge import JOINTS
    from follower_preview import PreviewFollower, MotionSettings
    from cartesian_path import CartesianPath
    from tests.bridge_fake import FakeBus
    from tests.test_sim_follower_bridge import fixture

    cal = fixture()
    bus = FakeBus(cal)
    follower = PreviewFollower(bus,cal,clock=time.monotonic)
    actual = follower.check_connection()
    follower.holding_status(actual)
    follower.arm(JOINTS)
    cart = CartesianPath(cal,demo=True,clock=time.monotonic)
    cart.align(actual,[.017,-.493,-.484,.977,-.737,-.1],[1]*6,verified=True)
    settings = MotionSettings(speed_degrees=35,acceleration=BOUNCE_ACCELERATION,output_limit=150,
                              gripper_contact=True,gripper_output_limit=150)
    return follower,cart,settings


def run():
    model = CL694()
    f,cart,settings = fake()
    q = np.array(cart.q_from_raw(f.holding_targets))
    policy,goal = build(model,q[:5],"goal")
    learner = Issued(goal.player)
    now = [0.]
    stream = Session(f,cart,settings,clock=lambda:now[0])
    trace = model.trial.worker._read(Path("artifacts/cl694_encounter_repeat/reset-0.json.gz"))
    history = trace["record"]["history"]
    grip = f.holding_targets["gripper"]
    def choose(q,ref):
        if policy.tick:
            policy.step(None,q)
        x = history[policy.tick][0]
        return policy.step(None if x is None else np.array(x),q)
    timings = []
    try:
        for i in range(0,len(history),2):
            now[0] = i/60
            start = time.perf_counter()
            row = stream.cycle(learner,choose,deadline=now[0]+1/30)
            timings.append(1000*(time.perf_counter()-start))
            assert f.holding_targets["gripper"]==grip
            assert all(v==BOUNCE_ACCELERATION for v in f.read("Acceleration").values())
            np.testing.assert_allclose(learner.expected,row["issued"][:5])
    finally:
        stream.hold()
    assert all(f.bus.values["Torque_Enable"].values())
    assert f.bus.values["Goal_Position"] == f.bus.values["Present_Position"]
    assert stream.stopped
    print(json.dumps(dict(fake_bus=True,cycles=len(stream.log),inverse_updates=learner.model.n,
                          acceleration_raw=settings.acceleration,
                          software_ms_p50_p95=np.percentile(timings,[50,95]).round(3).tolist())))
    # Each failure must end the session. A fresh fake owner is used per fault.
    for defect in ("deadline","ownership","lost_write"):
        f,cart,settings = fake()
        stream = Session(f,cart,settings,clock=lambda:0.)
        learner.reset()
        if defect=="lost_write":
            f.bus.drop_sync = True
        if defect=="ownership":
            f.owned.remove("wrist_flex")
        try:
            stream.cycle(learner,lambda *_: np.full(5,.05),
                         deadline=0. if defect=="deadline" else .03)
        except Exception as exc:
            print(defect,type(exc).__name__,str(exc))
        else:
            raise AssertionError(defect)
        assert stream.stopped and not stream.log and learner.start is None
        try:
            stream.cycle(learner,choose,deadline=.03)
        except RuntimeError as exc:
            assert "Session ended" in str(exc)
        else:
            raise AssertionError("Unexpected automatic restart")


if __name__=="__main__":
    run()
