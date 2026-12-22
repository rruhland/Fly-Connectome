"""Control 07. Actual Sandbox demo transport, simulated drive and images only."""
import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_goal import Goal
from scripts.continual.bounce_issued import Issued
from scripts.continual.bounce_servo import DEG
from scripts.continual.bounce_time import Clock
from .appearance import Appearance
from .control_score import build, panel_scores, PANELS as BASE
from .learner import CL694
from .rig_score import capture, survey
from .sandbox_demo import fake
from .sandbox_stream import Session
from .survey_score import move_cameras
from .wrist_score import encoder

ROOT = Path("artifacts/real_bouncing/control07")
PANELS = dict(dev=(467, {}), nominal=(11401, {}), load=(11501, BASE["load"][1]))
ROLES = ("hold","reset","frozen","issued","broken","cold","slow","fast","direct")
FACTORIAL = dict(nominal=11601, load=11701)
CELLS = dict(demo=("frozen",35,5), speed=("frozen",180,5),
             both=("frozen",180,100),
             **{role:(role,35,100) for role in ROLES[:6]})
CEILING = dict(nominal=11801,load=11901)
TOP = dict(a75=("frozen",35,75), a90=("frozen",35,90),
           **{r:(r,35,100) for r in ("frozen","reset","issued","hold","cold")},
           gain150=("frozen",35,100), gain200=("frozen",35,100))
GAINS = {"gain150":1.5,"gain200":2.}


class Profile:
    """Discrete stopping distance for a persistent target at 60 Hz."""
    def __init__(self, q, stride):
        self.q = q.copy()
        self.stride = stride
        self.step = np.zeros(5)

    def advance(self, target, speed, acceleration, direct=False):
        gap = target-self.q
        limit = .8*self.stride
        if direct:
            self.step = np.clip(gap, -limit, limit)
        else:
            v = np.minimum(limit, np.deg2rad(DEG*speed)/60)
            a = np.deg2rad(DEG*100*acceleration)/3600
            # Largest next increment that still allows a stop exactly at
            # the target with n-1 smaller increments. Preserve momentum on reversal.
            n = np.maximum(1., np.ceil((np.sqrt(1+8*abs(gap)/a)-1)/2))
            request = np.sign(gap)*np.minimum(v, abs(gap)/n+(n-1)*a/2)
            self.step += np.clip(request-self.step,-a,a)
        self.q += self.step
        return np.clip(self.step/self.stride, -.8, .8)


class Observer:
    """Record-only acknowledgement for comparator policies with their own updates."""
    def __init__(self, stride):
        self.stride = stride
        self.reset()

    def reset(self):
        self.last = None

    def observe(self, tick, q, reference):
        if self.last is not None:
            np.testing.assert_allclose(reference,self.last,rtol=0.,atol=1.e-8)

    def acknowledge(self, reference):
        self.last = reference.copy()


def play(world, model, arm, rig, seed, role, *, profile=None, gain=1.):
    world.reset(seed)
    f, cart, settings = fake()
    home = world.arena.joints.copy()
    cart.align(f.holding_targets,home.tolist(),[1]*6,verified=True)
    speed, accel = profile or {"slow":(10,5),"fast":(180,100)}.get(role,(35,5))
    settings = replace(settings,speed_degrees=speed,acceleration=accel)
    now = [0.]
    session = Session(f,cart,settings,clock=lambda:now[0])
    drive = Profile(home[:5],model.bank.stride)
    eyes = [Appearance(ellipses=True,rescue=True) for _ in range(2)]
    base = role if role in ("cold","reset") else "goal_frozen"
    policy, goal = build(model,home[:5],base)
    player = policy.motor.__self__.player
    if role == "cold":
        goal = Goal(player)
    learner = (Issued(player,broken=role=="broken") if role in ("issued","broken")
               else Observer(model.bank.stride))
    queue, clock, previous = {}, Clock(), None
    def choose(q, ref):
        if role == "hold":
            return np.zeros(5)
        if policy.tick:
            assert not policy.step(None,q).any()
        return policy.step(packet,q)
    gaps, missing = [], 0
    try:
        for t in range(360):
            now[0] = t/60
            if t%3 == 1:
                images = capture(world,seed+t//30)
                marks = [eye.locate(images[k][:,:,::-1].copy())
                         for eye,k in zip(eyes,("left","wrist"))]
                queue[t+3] = rig.locate(arm,encoder(world),*marks)
            if t in queue:
                point = queue.pop(t)
                missing += int(point is None)
                clock.capture((t-3)/60,point)
            if t%2 == 0:
                packet = None
                position = clock.read((t-3)/60,True)
                if position is not None and previous is not None:
                    packet = np.r_[position,30*(position-previous),0.]
                previous = position
                f.bus.values["Present_Position"] = cart.raw_from_q(world.arena.joints.tolist())
                row = session.cycle(learner,choose,deadline=now[0]+1/30)
                target = np.array(row["issued"][:5])
                gaps.append(np.max(abs(np.rad2deg(target-row["q"][:5]))))
                regs = f.bus.values
                velocity = regs["Goal_Speed"]["wrist_flex"]
                acceleration = regs["Acceleration"]["wrist_flex"]
                assert velocity == settings.speed_raw and acceleration == accel
            action = drive.advance(target,velocity,acceleration*gain,role=="direct")
            if world.step(np.r_[action,0.]):
                break
    finally:
        session.hold()
    events = [e for e in world.record()["events"] if e["kind"]=="bounce"]
    return dict(score=world.score, early=sum(e["time"]<=1.5 for e in events),
                ticks=world.ticks, end=world.reason or "censored", expired=policy.stop,
                rises=[e["rise"] for e in events], missing=missing,
                gap_deg_p50_p95=np.percentile(gaps,[50,95]).round(3).tolist(),
                cycles=len(session.log), updates=player.model.n,
                height_updates=len(goal.updates) if goal else 0)


def run(panel, model, *, factorial=False, ceiling=False):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    seed, cfg = PANELS[panel]
    root = ROOT
    cells = {role:(role,None) for role in ROLES}
    if factorial or ceiling:
        seed = (FACTORIAL if factorial else CEILING)[panel]
        root = ROOT.parent/("control08" if factorial else "control09")
        profiles = CELLS if factorial else TOP
        cells = {name:(role,(speed,accel)) for name,(role,speed,accel) in profiles.items()}
    rows = []
    with closing(WristWorld(physics=cfg)) as world:
        move_cameras(physics,world)
        data = survey(world)
        policy,_ = build(model,encoder(world),"reset")
        arm = policy.motor.__self__.player.arm
        rig = data.refine(arm,data.fit(arm))
        for i in range(seed,seed+(1 if panel=="dev" else 4)):
            entries = {}
            for name,(role,settings) in cells.items():
                scores = play(world,model,arm,rig,i,role,profile=settings,gain=GAINS.get(name,1.))
                print(i,name,scores["score"],scores["gap_deg_p50_p95"],scores["expired"],flush=True)
                entries[name] = scores
            rows.append(dict(seed=i,roles=entries))
    data = dict(panel=panel,scores=panel_scores(rows),rows=rows)
    if factorial or ceiling:
        data["cells"] = profiles
    if ceiling:
        data["simulated_acceleration_gains"] = GAINS
    (root/f"{panel}.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--factorial",action="store_true")
    group.add_argument("--ceiling",action="store_true")
    args = parser.parse_args()
    if (args.factorial or args.ceiling) and "dev" in args.panels:
        parser.error("The profile comparisons use nominal and load panels only")
    model = CL694()
    for panel in args.panels:
        run(panel,model,factorial=args.factorial,ceiling=args.ceiling)
