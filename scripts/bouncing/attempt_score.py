"""Full single-drop rehearsal on the Sandbox test bus. No hardware imports at startup."""
import argparse
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_mount import outline
from scripts.continual.bounce_survey import blade
from .appearance import Appearance
from .attempt import Attempt, EndTrial
from .control_score import PANELS, build, panel_scores
from .feed import Frames, collect
from .learner import CL694
from .live_rig import LiveRig
from .profile_score import Profile
from .rig_score import capture
from .sandbox_demo import fake
from .sandbox_stream import Session
from .survey_score import move_cameras
from .wrist_score import encoder

ROOT = Path("artifacts/real_bouncing/control11")
SEEDS = dict(dev=473, nominal=12301,load=12401,lag=12501)


class Camera:
    def __init__(self):
        self.detector = Appearance(ellipses=True,rescue=True)
        self.rows = []

    def expose(self,rgb,t,table):
        mark = self.detector.locate(rgb[:,:,::-1].copy())
        face = outline(rgb) if table else None
        self.rows.append(dict(stamp=t,mode="auto",fast=False,ball=mark,
                              blade=face[0] if face else blade(rgb) if table else None,
                              shape=face[1] if face else None))
        del self.rows[:-12]


def register(world,arm):
    rng = np.random.default_rng(309)
    rig = None
    frames = Frames(-100)
    for i in range(32):
        world.reset(30900+i)
        left,right = Camera(),Camera()
        action = rng.uniform(-1,1,5)*.32
        for t in range(12):
            now = -40+i+t/60
            if t%3==1:
                rgb = capture(world,i+t//3)
                left.expose(rgb["left"],now,True)
                right.expose(rgb["wrist"],now,False)
                if rig is None:
                    rig = LiveRig(arm,-100,shape=rgb["left"].shape)
            if rig is not None:
                collect(rig,frames,dict(table=left.rows,arm=right.rows),now,encoder(world))
            if world.step(np.r_[action,0.]):
                break
    rig.solve()
    return rig


def play(world,model,rig,seed,role,skew, *, audit=None, factory=Attempt, disturbance=None):
    world.reset(seed)
    views = deepcopy(rig)
    f,cart,settings = fake()
    home = world.arena.joints.copy()
    cart.align(f.holding_targets,home.tolist(),[1]*6,verified=True)
    now = [0.]
    session = Session(f,cart,settings,clock=lambda:now[0])
    drive = Profile(home[:5],model.bank.stride)
    trial = factory(session,views,model,role,0.)
    left,right = Camera(),Camera()
    target = home[:5].copy()
    reason = "censored"
    try:
        # Hold a new release still for 0.5 s. Both views see the object.
        # Advance the trial clock. No physical state enters the controller.
        for t in range(-30,360):
            now[0] = (t+30)/60
            if t%3 in {1,(1+skew)%3}:
                rgb = capture(world,seed+max(0,t)//30)
                if t%3==1:
                    left.expose(rgb["left"],now[0],True)
                if t%3==(1+skew)%3:
                    right.expose(rgb["wrist"],now[0],False)
            if t%2==0:
                def available(camera):
                    return [r for r in camera.rows if r["stamp"] <= now[0]-1/60+1.e-9]
                data = dict(table=available(left),arm=available(right))
                reading = world.arena.joints.copy()
                if disturbance is not None:
                    reading = disturbance.sensor(t,reading)
                f.bus.values["Present_Position"] = cart.raw_from_q(reading.tolist())
                row = trial.cycle(data,now[0]+1/30)
                target = np.array(row["issued"][:5])
                if t < 0 and not np.allclose(home[:5],target):
                    raise RuntimeError("False release during stationary prefix")
            if t < 0:
                continue
            applied = target if disturbance is None else disturbance.drive(t,target,home[:5],drive.q)
            action = drive.advance(applied,settings.speed_raw,settings.acceleration)
            if world.step(np.r_[action,0.]):
                reason = world.reason
                break
    except EndTrial as exc:
        reason = str(exc)
    finally:
        session.hold()
    if audit is not None:
        audit(trial)
    if not all(f.bus.values["Torque_Enable"].values()):
        raise AssertionError("Lost hold")
    events = [e for e in world.record()["events"] if e["kind"]=="bounce"]
    return dict(score=world.score,early=sum(e["time"]<=1.5 for e in events),
                ticks=world.ticks,end=reason,rises=[e["rise"] for e in events],
                samples=len(trial.samples),clips=trial.clips,
                updates=trial.drop.player.model.n,cycles=len(session.log),
                trigger_ms=None if trial.active is None else round(1000*(trial.active-.5),2))


def run(panel,model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    with closing(WristWorld(physics=PANELS[panel][1])) as world:
        move_cameras(physics,world)
        policy,_ = build(model,encoder(world),"reset")
        rig = register(world,policy.motor.__self__.player.arm)
        print("Survey",rig.status(),flush=True)
        for j in range(2 if panel=="dev" else 4):
            seed = SEEDS[panel]+j
            skew = (0,1)[j%2] if panel=="dev" else (1,-1)[j%2]
            roles = {}
            for role in ("hold","reset","frozen","compete","issued","cold"):
                result = play(world,model,rig,seed,role,skew)
                print(seed,role,result["score"],result["end"],result["trigger_ms"],flush=True)
                roles[role] = result
            rows.append(dict(seed=seed,skew=skew,roles=roles))
    report = dict(survey=rig.status(),rows=rows,scores=panel_scores(rows))
    (ROOT/f"{panel}.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    args = parser.parse_args()
    model = CL694()
    for panel in args.panels:
        run(panel,model)
