"""Desk 03. Finite moving blade, horizontal escape and delayed camera marks.

Simulation only. Motor input is the same causal Desk observation interface
used in Ready. All world and contact state stays on the evaluator side.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_balance import Level
from .attempt import EndTrial
from .desk_score import start, build, CL694, HOME

DT = 1/300
RELEASE = .5
RADIUS = .020
ROLES = ("hold","reset","pan_cold","pan_frozen","pan","level_cold","level_frozen","level","carry")


@dataclass(frozen=True)
class Body:
    fps: int
    delay: float
    lag: float
    speeds: tuple
    acceleration: float
    slack: float
    noise: float
    loss: float


BODIES = {
    "bright":Body(30,.020,.014,(35,35,35,35,35),760,.10,.03,.015),
    "room":Body(20,.039,.034,(30,25,30,30,30),490,.35,.05,.075),
    "slow":Body(30,.034,.077,(18,0,0,11,19),160,.72,.04,.10),
    "shift":Body(20,.053,.043,(22,11,8,19,23),215,.59,.08,.15),
}


def unit(x):
    return x/np.linalg.norm(x)


class Drive:
    """Delayed rate and acceleration limited targets. A zero ceiling means stuck."""
    def __init__(self,q,body):
        self.q,self.goal = q.copy(),q.copy()
        self.velocity = np.zeros(5)
        self.speed = np.deg2rad(body.speeds)
        self.slack = np.deg2rad(body.slack)
        self.a = np.deg2rad(body.acceleration)
        self.delay = .010+body.lag
        self.queue = deque()

    def issue(self,t,target):
        self.queue.append((t+self.delay,np.array(target[:5])))

    def advance(self,t):
        while self.queue and self.queue[0][0]<=t+1.e-9:
            self.goal = self.queue.popleft()[1]
        delta = self.goal-self.q
        self.integrate(delta,self.speed,self.a)

    def integrate(self,delta,speed,acceleration):
        distance = np.maximum(0.,abs(delta)-self.slack)
        desired = np.sign(delta)*np.minimum(speed,np.sqrt(2*acceleration*distance))
        self.velocity += np.clip(desired-self.velocity,-acceleration*DT,acceleration*DT)
        self.q += DT*self.velocity


def trace_error(record,*,profiles=BODIES,drive_factory=Drive):
    """Replay issued changes about a loaded equilibrium, without fitting a drive."""
    active = record["active"]
    if active is None:
        raise ValueError("Expected a release")
    rows = [r for r in record["exchanges"] if r["sampled"]>=active]
    if len(rows)<2:
        raise ValueError("Expected feedback after the first command")
    t0 = rows[0]["sampled"]
    q = np.array([r["q"][:5] for r in rows])
    ref = np.asarray(rows[0]["ref"][:5])
    result = dict(samples=len(rows),duration_ms=round(1000*(rows[-1]["sampled"]-t0)),
                  measured_span=np.degrees(np.ptp(q,axis=0)).round(3).tolist(),mae_deg={})
    for name,body in profiles.items():
        drive = drive_factory(q[0],body)
        estimates = []
        step = 0
        for r in rows:
            while (step+1)*DT<=r["sampled"]-t0+1.e-9:
                drive.advance(step*DT)
                step += 1
            estimates.append(drive.q.copy())
            if r["wrote"]:
                drive.issue(r["sampled"]-t0,q[0]+np.asarray(r["issued"][:5])-ref)
        error = np.degrees(np.abs(q[1:]-estimates[1:])).mean(axis=0)
        result["mae_deg"][name] = error.round(3).tolist()
    return result


def collision(velocity,spin,normal,surface,restitution,friction):
    """Impulse per unit mass for a thin spherical shell against a massive surface."""
    arm = -RADIUS*normal
    relative = velocity+np.cross(spin,arm)-surface
    closing = relative@normal
    if closing>=0:
        return velocity,spin
    normal_step = -(1+restitution)*closing
    tangent = relative-closing*normal
    # I = 2 m R² / 3. Bound the sticking impulse by Coulomb friction.
    slide = -tangent*min(.4,friction*normal_step/max(np.linalg.norm(tangent),1.e-12))
    return velocity+normal*normal_step+slide, spin+np.cross(arm,slide)*1.5/RADIUS**2


class World:
    """Local linearization of blade translation and orientation about the drop pose."""
    def __init__(self,arm,q,rng):
        self.jac = arm.tangent(q)[:3]*rng.uniform(.94,1.06,(1,5))
        self.home = q.copy()
        self.mount = rng.normal(0.,np.deg2rad(1.05),2)
        self.flex = rng.uniform(.86,1.12)
        self.g = rng.uniform(9.25,10.35)
        self.bounce = rng.uniform(.61,.86)
        self.friction = rng.uniform(.08,.32)
        self.drag = rng.uniform(.07,.16)
        self.blade,self.normal = self.pose(q)
        self.ball = np.r_[rng.normal(0.,.009,2),rng.uniform(.17,.235)+.026]
        self.v = np.r_[rng.normal(0.,.024,2),0.]
        self.spin = rng.normal(0.,2.,3)
        self.events = []
        self.finished = None

    def pose(self,q):
        # True grip is independently near horizontal. Pitch depends on all
        # three coplanar joints, with independent residual roll and flex.
        dq = q-self.home
        p = q[0]
        pitch,roll = self.mount+self.flex*np.array([dq[1:4].sum(),dq[4]])
        c,s = np.cos(p),np.sin(p)
        n = unit(np.array([s*pitch-c*roll,c*pitch+s*roll,1.]))
        return self.jac@dq,n

    def advance(self,t,q):
        prev,n0 = self.blade,self.normal
        self.blade,self.normal = self.pose(q)
        if t<=RELEASE:
            return
        self.v *= 1.-DT*self.drag*np.linalg.norm(self.v)
        self.v[2] -= self.g*DT
        self.ball += DT*self.v
        n = self.normal
        offset = self.ball-self.blade
        separation = offset@n
        if self.events:
            e = self.events[-1]
            e["rise"] = max(e["rise"],round(float(1000*(self.ball[2]-e["z"])),1))
        if separation>RADIUS+.006:
            return
        radial = offset-n*separation
        radius = np.linalg.norm(radial)
        angular = np.cross(n0,n)/DT
        surface = (self.blade-prev)/DT+np.cross(angular,radial)
        if (self.v-surface)@n>=0:
            return
        if radius>.076:
            self.finished = "edge"
            return
        self.ball += n*(RADIUS+.006-separation)
        self.v,self.spin = collision(self.v,self.spin,n,surface,self.bounce,self.friction)
        self.events.append(dict(ms=round(1000*(t-RELEASE)),rise=0.,z=float(self.ball[2]),
            radial=round(float(radius*1000),1),tilt=round(float(np.rad2deg(np.arccos(n[2]))),2),
            speed=round(float(surface[2]),3)))
        if self.v[2]<.37:
            self.finished = "low"


class Camera:
    """Independent shutter phases, delayed delivery, lateral drift and wrist dropout."""
    def __init__(self,body,rng):
        self.body = body
        self.r = rng.uniform(68,98)
        self.origin = rng.uniform([315,341],[455,403])
        self.scale = self.r/.076*rng.uniform(.92,1.04)
        angle = rng.uniform(0.,2*np.pi)
        self.horizontal = np.array([np.cos(angle),np.sin(angle)])
        self.times = rng.uniform(0.,1/body.fps,2)
        self.rows = {"table":deque(maxlen=12),"arm":deque(maxlen=12)}
        self.rng = rng

    def ball_center(self,ball):
        return self.origin+self.scale*np.array([self.horizontal@ball[:2],-ball[2]])

    def capture(self,t,w):
        for i,stream in enumerate(self.rows.values()):
            if self.times[i]>t:
                continue
            e = self.rng.normal(size=5)
            self.times[i] += 1/self.body.fps+np.clip(.003*e[0],-.006,.006)
            blade = self.origin+self.scale*np.array([self.horizontal@w.blade[:2],-w.blade[2]])
            if i==0:
                xy = self.ball_center(w.ball)
                r = self.scale*RADIUS*(1+.05*abs(w.v[2]))
            else:
                xy = [320+900*(w.ball[1]-w.blade[1]),322-1000*(w.ball[2]-w.blade[2])]
                r = 27.
            x,y = xy+1.5*e[1:3]
            loss = self.body.loss*(1.5 if i else 1.)
            seen = self.rng.random()>=loss and r<x<640-r and r<y<480-r
            mark = [x,y,r*(1+.035*e[3])] if seen else None
            stream.append(dict(stamp=t+self.body.delay,mode="auto",fast=self.body.fps==30,
                               ball=mark,blade=blade+e[3:] if not i else None))

    def feed(self,t):
        return {k:[r for r in v if r["stamp"]<=t-.008] for k,v in self.rows.items()}


def run(model,arm,seed,body,role,*,configure=None,memory=None,camera_factory=Camera,
        world_factory=World,drive_factory=Drive,after=None,start_factory=start,fixture=None):
    rng = np.random.default_rng(seed)
    home = HOME+np.deg2rad(rng.uniform(-3,3,5))
    if fixture is not None:
        home = fixture.pose(home)
    world = world_factory(arm,home,rng)
    if fixture is not None:
        fixture.initialize(world)
    camera = camera_factory(body,np.random.default_rng(seed+100000))
    drive = drive_factory(home,body)
    if hasattr(camera,"drive_saving"):
        drive.delay -= camera.drive_saving
    errors = np.deg2rad(rng.normal(0.,body.noise,(100,5)))
    now = [0.]
    reference = np.r_[camera.origin,camera.r]+rng.normal(size=3)*[1.5,1.5,2.5]
    base = "pan" if role=="carry" else role.replace("level","pan")
    trial = start_factory(model,arm,home,base,body.fps==30,reference,now,memory)
    if role.startswith("level") or role=="carry":
        player = trial.drop.player
        player.arm = Level(player.arm,trial.home)
    if configure:
        configure(trial)
    session = trial.session
    end,first = None,None
    due = getattr(camera,"initial_tick",0)
    idle_interval = getattr(trial,"idle_interval",None)
    for i in range(900):
        t = now[0] = i*DT
        if i:
            drive.advance(t-DT)
            world.advance(t,drive.q)
        if world.events and "active" not in world.events[-1]:
            world.events[-1]["active"] = bool(trial.active is not None and end is None and role!="hold")
        if world.finished:
            break
        camera.capture(t,world)
        if i==due and end is None:
            reading = np.r_[drive.q+errors[i//10],0.]
            session.follower.bus.values["Present_Position"] = session.cart.raw_from_q(reading.tolist())
            try:
                row = trial.cycle(camera.feed(t),t+.050)
            except EndTrial as exc:
                end = str(exc)
                drive.queue.clear()
                drive.goal = drive.q.copy()
            else:
                if first is None and max(abs(row["issued"][:5]-home))>np.deg2rad(.15):
                    first = t
                drive.issue(t,row["issued"])
                interval = (idle_interval(t) if idle_interval is not None and trial.active is None
                            else 1/30)
                due = i+round(interval/DT)
    hits = world.events
    result = dict(trigger=trial.active is not None,early=trial.active is not None and trial.active<RELEASE,
                first_ms=None if first is None else round(1000*(first-RELEASE)),
                hits=hits,end=world.finished or "time",end_ms=round(1000*(t-RELEASE)),controller=end,
                updates=trial.drop.player.model.n)
    if hasattr(camera,"initial_tick"):
        result["initial_tick"] = camera.initial_tick
        result["idle_reads"] = sum(not r["wrote"] for r in session.log)
        result["age_ms"] = next((round(1000*(trial.active-p["stamp"]),2)
                                 for p in reversed(trial.samples)
                                 if p["sampled"]==trial.active),None)
    if after:
        after(result,trial,drive,now,camera,world)
    return result,trial


def summarize(rows):
    result = {}
    for role in rows[0]:
        runs = [r[role] for r in rows]
        hits = [r["hits"] for r in runs]
        first = [events[0] for events in hits if events]
        result[role] = dict(triggers=sum(r["trigger"] for r in runs),false=sum(r["early"] for r in runs),
            up=sum(h["speed"]>.01 for h in first),
            first_mm=round(float(np.median([h["rise"] for h in first])),1) if first else None,
            first_tilt=round(float(np.median([h["tilt"] for h in first])),2) if first else None,
            second=sum(len(h)>=2 for h in hits),third=sum(len(h)>=3 for h in hits),
            live_second=sum(len(h)>=2 and h[1]["active"] for h in hits),
            later_up=sum(e["active"] and e["speed"]>.01 for h in hits for e in h[1:]),
            repeat=sum(sum(e["rise"]>=45 and e["speed"]>.01 and e["active"] for e in h)>=2 for h in hits),
            band=sum(120<=e["rise"]<=200 for h in hits for e in h),
            playable=sum(e["rise"]>=45 for h in hits for e in h),edge=sum(r["end"]=="edge" for r in runs))
    return result


def compare(rows,role,prior):
    def score(row):
        return sum(120<=e["rise"]<=200 for e in row["hits"])
    change = [score(r[role])-score(r[prior]) for r in rows]
    return dict(gained=sum(x>0 for x in change),lost=sum(x<0 for x in change),
                net=sum(change),without_best=sum(change)-max(0,max(change)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=93500)
    parser.add_argument("--count",type=int,default=16)
    parser.add_argument("--out",type=Path,default=Path("runs/desk/plate.json"))
    args = parser.parse_args()
    if args.count<=0:
        parser.error("count must be positive")
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    result,all_rows,memory = {},[],None
    for i,(name,body) in enumerate(BODIES.items()):
        rows = []
        first = args.start+i*args.count
        for seed in range(first,first+args.count):
            row = {r:run(model,arm,seed,body,r)[0] for r in ROLES if r!="carry"}
            row["carry"],trial = run(model,arm,seed,body,"carry",memory=memory)
            memory = trial.drop.learner.export()
            rows.append(row)
        report = summarize(rows)
        print(name,report["level"],flush=True)
        result[name] = dict(first=first,summary=report,rows=rows)
        all_rows.extend(rows)
    changes = {role+" vs "+prior:compare(all_rows,role,prior) for role,prior in
               (("level","pan"),("level","level_cold"),("level","level_frozen"),("carry","level"))}
    report = dict(summary=summarize(all_rows),changes=changes)
    print(changes)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(dict(start=args.start,cases=result,**report),allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
