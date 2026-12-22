"""Body 07. Measure the attended reversal signal using only the demo follower."""
import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_response import match
from scripts.continual.bounce_servo import AXES
from .control_score import PANELS
from .identify import Excite
from .profile_score import Observer, Profile
from .sandbox_demo import fake
from .sandbox_stream import Session

ROOT = Path("artifacts/real_bouncing/body07")


def measure(world, axis, speed, acceleration):
    world.reset(444)
    f,cart,settings = fake()
    home = world.arena.joints.copy()
    cart.align(f.holding_targets,home.tolist(),[1]*6,verified=True)
    drive = Profile(home[:5],world.limits[0][:5])
    learner = Observer(drive.stride)
    probe = Excite(axis,home,cart.context()["joint_limits"])
    now = [0.]
    session = Session(f,cart,replace(settings,speed_degrees=speed,acceleration=acceleration),
                      clock=lambda:now[0])
    try:
        for t in range(144):
            now[0] = t/60
            if t%2 == 0:
                f.bus.values["Present_Position"] = cart.raw_from_q(world.arena.joints.tolist())
                row = session.cycle(learner,probe,deadline=now[0]+1/30)
                target = np.array(row["issued"][:5])
                regs = f.bus.values
            action = drive.advance(target,regs["Goal_Speed"][AXES[axis]],
                                   regs["Acceleration"][AXES[axis]])
            # No ball interactions in an identification session.
            world.arena.ball[:] = [0.,0.,2.]
            world.arena.velocity[:] = 0.
            if world.step(np.r_[action,0.]):
                raise RuntimeError(world.reason)
    finally:
        session.hold()
    return dict(axis=AXES[axis],exchanges=session.log,demo=True)


def run(dev):
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    cases = []
    for panel in (["nominal"] if dev else ["load","lag"]):
        with closing(WristWorld(physics=PANELS[panel][1])) as world:
            for j in ([3] if dev else [3,2]):
                profiles = [(10,5),(10,100)] + ([] if dev else [(35,8),(35,75)])
                for speed, accel in profiles:
                    sample = measure(world,j,speed,accel)
                    result = match(sample)
                    name = sample["axis"]
                    print(panel,name,speed,accel,result["status"],result.get("early_mae_deg"))
                    cases.append(dict(panel=panel,axis=name,speed=speed,acceleration=accel,
                                      expected="gradual" if accel<10 else "responsive",result=result))
    path = ROOT/("dev.json" if dev else "test.json")
    path.write_bytes((json.dumps(cases,indent=2,allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev",action="store_true")
    run(parser.parse_args().dev)
