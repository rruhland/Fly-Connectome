"""Desk 07. Directional drives and measured return after an optical loss. Offline."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_lift_range import LiftRange
from scripts.continual.bounce_pitch import response, strength
from .attempt import EndTrial
from .pitch_score import PROFILES, TRANSFER, Grip, assisted, paired, report
from .plate_score import Body, CL694, Drive, DT, HOME, World, build, run
from .ready import Return
from .sandbox_stream import Session


@dataclass(frozen=True)
class Loaded(Body):
    lowering: tuple
    down_acceleration: float


LOADS = {
    "wrist":Loaded(30,.034,.061,(18,0,0,11,19),160,.33,.04,.10,(0,31,11),900),
    "partial":Loaded(30,.027,.041,(27,2,5,18,25),265,.43,.06,.05,(18,29,26),625),
    "dim":Loaded(20,.046,.048,(22,0,2,14,20),180,.52,.08,.13,(18,24,28),510),
    "joint":Loaded(30,.031,.032,(31,16,0,30,27),480,.35,.045,.04,(27,35,33),700),
}

CHANGED = {
    "slip":Loaded(20,.042,.041,(28,0,0,13,23),185,.42,.06,.08,(19,29,27),660),
    "weak":Loaded(30,.029,.049,(27,4,1,19,29),215,.55,.07,.09,(24,26,28),620),
    "flex":Loaded(30,.023,.028,(30,23,16,0,28),475,.21,.06,.05,(31,32,30),810),
    "lift":Loaded(30,.023,.036,(30,0,25,23,27),320,.32,.05,.07,(34,30,32),740),
}


def sustain_speed(height,restitution,drag,g=9.81):
    """Ideal vertical surface speed for equal-height returns with quadratic drag.

    Evaluate the continuous limit of the plate model, in SI units. This is
    a diagnostic for centered hits and never an input to the controller.
    """
    if not (height>0 and 0<=restitution<=1 and drag>=0 and g>0):
        raise ValueError("Invalid vertical return parameters")
    if drag:
        up = np.sqrt(g/drag*np.expm1(2*drag*height))
        down = np.sqrt(-g/drag*np.expm1(-2*drag*height))
    else:
        up = down = np.sqrt(2*g*height)
    return (up-restitution*down)/(1+restitution)


def score(rows):
    metrics = report(rows)
    for k,m in metrics.items():
        trials = [row[k] for row in rows]
        good = [r for r in trials if r["settled"]]
        times = [r["return_ms"] for r in good]
        m.update(returned=len(good),return_ms=float(np.median(times)) if times else None,
                 rejected=sum(r["arrived"] is False for r in trials),
                 drift=sum(bool(r["arrived"]) and not r["settled"] for r in trials),
                 repeat_return=sum(len(assisted(r))>=2 for r in good))
    return metrics


class LoadDrive(Drive):
    """Pitch axes can lower more quickly than they can lift in this pose."""
    def __init__(self,q,body):
        super().__init__(q,body)
        self.down = self.speed.copy()
        self.down[1:4] = np.deg2rad(body.lowering)
        self.down_a = np.full(5,self.a)
        self.down_a[1:4] = np.deg2rad(body.down_acceleration)

    def advance(self,t):
        while self.queue and self.queue[0][0]<=t+1.e-9:
            self.goal = self.queue.popleft()[1]
        delta = self.goal-self.q
        self.integrate(delta,np.where(delta>0,self.down,self.speed),
                       np.where(delta>0,self.down_a,self.a))


def recovery(seed,noise):
    """Let the controller see the ball disappear, then run the Ready return."""
    def after(result,trial,drive,now,camera,world):
        result.update(arrived=None,return_ms=None,settled=None,miss_deg=None)
        if trial.active is None:
            return
        session = trial.session
        rng = np.random.default_rng(seed+200000)
        def read():
            q = drive.q+np.deg2rad(rng.normal(0.,noise,5))
            session.follower.bus.values["Present_Position"] = session.cart.raw_from_q(q.tolist()+[0.])
        def advance():
            drive.advance(now[0])
            now[0] += DT
        # Contact count is closed. Continue the public optical stream with
        # out-of-frame marks until the player expires. No event flag enters it.
        if result["controller"] is None:
            world.ball[2] = 2.
            # The passive comparator never advances the optical player.
            # Its normal six-second attempt timeout still applies.
            for _ in range(1830):
                camera.capture(now[0],world)
                if now[0]-session.last>=1/30-1.e-8:
                    read()
                    try:
                        row = trial.cycle(camera.feed(now[0]),now[0]+.050)
                    except EndTrial as exc:
                        result["controller"] = str(exc)
                        break
                    drive.issue(now[0],row["issued"])
                advance()
            else:
                raise RuntimeError("Attempt did not expire")
        # The fixture's pause retargets the latest encoder sample. Model
        # immediate braking on hold. Return starts from the achieved pose.
        if not session.stopped:
            session.hold()
        drive.goal = np.asarray(session.cart.q_from_raw(session.follower.holding_targets)[:5])
        drive.queue.clear()
        drive.velocity.fill(0.)
        before = trial.drop.player.model.n
        back = Return(trial.home)
        stream = Session(session.follower,session.cart,session.settings,clock=lambda:now[0])
        for i in range(60):
            for _ in range(10):
                advance()
            read()
            row = stream.cycle(back,back.choose,deadline=now[0]+.050)
            drive.issue(now[0],row["issued"])
            if back.arrived(row):
                result["return_ms"] = round((i+1)*1000/30)
                break
        result["arrived"] = result["return_ms"] is not None
        # Check whether the arm was still moving when return was declared.
        for _ in range(90):
            advance()
        error = np.degrees(abs(drive.q-trial.home))
        result["miss_deg"] = error.round(3).tolist()
        result["settled"] = bool(result["arrived"] and max(error)<1.5)
        assert trial.drop.player.model.n==before
        result["updates"] = before
    return after


ROLES = dict(hold="hold",reset="reset",ready="pan",fixed="pan",adapt="pan",
             fresh="pan",frozen="pan_frozen",cold="pan_cold")


def changes(rows,prior,role="fixed"):
    result = paired(rows,prior,role)
    def value(entry):
        return int(bool(entry["settled"]) and len(assisted(entry))>=2)
    delta = [value(r[role])-value(r[prior]) for r in rows]
    result["repeat_return"] = dict(gained=delta.count(1),lost=delta.count(-1))
    return result


def panel(start,count,*,transfer=False,initial=None,roles=ROLES):
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    memory = dict.fromkeys(("ready","adapt","fixed"),initial)
    weights = dict.fromkeys(roles,0.)
    cases,all_rows,switch = {},[],[]
    profiles = ({**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES})
    for i,(name,body) in enumerate(profiles.items()):
        first = start+i*count
        rows = []
        for seed in range(first,first+count):
            row = {}
            for k,role in roles.items():
                def configure(t):
                    if k in ("reset","hold"):
                        return
                    t.pitch_weight = weights[k]
                    if k=="adapt":
                        t.lift_range = LiftRange()
                    elif k!="ready":
                        t.use_follow_through()
                r,trial = run(model,arm,seed,body,role,configure=configure,
                              memory=memory.get(k),world_factory=Grip if transfer else World,
                              drive_factory=LoadDrive if isinstance(body,Loaded) else Drive,
                              after=recovery(seed,body.noise))
                r["weight"] = trial.pitch_weight
                travel = response(trial.session.log,trial.active)
                if travel is not None:
                    weights[k] = strength(travel)
                if k in memory:
                    memory[k] = trial.drop.learner.export()
                row[k] = r
            rows.append(row)
        cases[name] = dict(first=first,summary=score(rows),rows=rows)
        all_rows.extend(rows)
        if i:
            switch.extend(rows[:2])
        print(name,[(k,s["band"],s["repeat_return"],s["returned"]) for k,s in
                    cases[name]["summary"].items() if k in memory],flush=True)
    return dict(start=start,count=count,transfer=transfer,summary=score(all_rows),
                switch=score(switch),loaded=score(all_rows[:4*count]),
                paired={k:changes(all_rows,k) for k in roles if k!="fixed"},cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=96000)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--out",type=Path,default=Path("runs/desk/load.json"))
    args = parser.parse_args()
    if args.count<=0:
        parser.error("count must be positive")
    data = panel(args.start,args.count,transfer=args.transfer)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
