"""Offline vertical stress rig with causal camera and actuator delays. No hardware."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from .attempt import Attempt, EndTrial
from .control_score import build
from .desk import Desk
from .learner import CL694
from .sandbox_demo import fake
from .sandbox_stream import Session

HOME = np.deg2rad([39.2,-108.5,80.5,19.6,-88.4])
MODES = ("hold","reset","pan_frozen","pan_cold","pan","unshifted")
# Hz, acquisition-to-host delay, extra command lag, pitch speed ceilings,
# breakaway gap (degrees), frame loss. Scenarios, not identified constants.
CASES = {
    "clear": (30,.012,.015,(35,35,35),.15,.0),
    "auto": (20,.041,.035,(35,35,35),.45,.06),
    "loaded": (30,.035,.065,(4,0,12),.65,.10),
    "occluded": (20,.052,.055,(12,6,18),.8,.24),
}


def start(model,arm,q,role,fast,blade,now,memory=None,*,lift_counts=None):
    f,c,s = fake()
    c.align(f.holding_targets,q.tolist()+[0.],[1]*6,verified=True)
    if lift_counts is not None:
        # Restrict legal commands in the fake session, leaving physical
        # readback unclipped so the plant may overshoot or report noise.
        context = c.context
        def bounded():
            view = context()
            for i,count in enumerate(lift_counts,1):
                low = q[i]-count*2*np.pi/4095
                view["joint_limits"][i][0] = max(low,view["joint_limits"][i][0])
            return view
        c.context = bounded
    session = Session(f,c,s,clock=lambda:now[0],idle_readback=True)
    u,v,r = blade
    marks = [dict(blade=[u,v],shape=np.diag([r*r,(.28*r)**2])) for _ in range(4)]
    desk = Desk.acquire(arm,q,dict(table=marks),fast)
    return Attempt(session,desk,model,role,0.,memory=memory)


def simulate(model,arm,seed,case,role,*,memory=None,policy=None):
    """The controller sees only delayed 2D marks and encoder/goal readbacks.

    A vertical collision model isolates lift timing. It cannot score lateral
    misses, spin, grip slip or real contact. Hold stays in the same world.
    """
    rng = np.random.default_rng(seed)
    hz,delay,lag,limits,dead,loss = CASES[case]
    fast = hz==30
    nominal = HOME+np.deg2rad(rng.uniform(-3,3,5))
    q = nominal.copy()
    origin = arm.pose(q)[0,2]
    height = rng.uniform(.155,.255)
    gravity = rng.uniform(8.8,10.8)
    bounce = rng.uniform(.57,.87)
    radius = rng.uniform(66,102)
    u,v = rng.uniform(325,450),rng.uniform(340,403)
    scale = radius/.076*rng.uniform(.90,1.04)
    now = [0.]
    if role=="unshifted":
        from unittest.mock import patch
        with patch("scripts.continual.bounce_desk.advance_contact"):
            trial = start(model,arm,q,"pan",fast,[u,v,radius],now,memory)
    else:
        trial = start(model,arm,q,role,fast,[u,v,radius],now,memory)
    session = trial.session
    if policy is not None:
        policy(trial)
    release = .5
    z,dz,pad = height,0.,0.
    data = {"table":[],"arm":[]}
    exposures = [rng.uniform(0,1/hz),rng.uniform(0,1/hz)]
    drive = deque()
    target = q.copy()
    speed = np.deg2rad([35,*limits,35])
    active,first,moved = None,None,None
    rises = []
    impact = closing_speed = None
    end = "time"
    # Pre-draw noise so policy differences cannot change the next disturbance.
    noise = rng.standard_normal((180,2,6))
    period = 1/300
    for step in range(900):
        t = step*period
        for j,name in enumerate(data):
            if t<exposures[j]:
                continue
            e = noise[len(data[name]),j]
            exposures[j] += 1/hz + np.clip(e[0]*.003,-.008,.008)
            mark = None
            if loss==0 or rng.random()>=loss:
                if j==0:
                    mark = [u+2*e[2],v-scale*(z+.026)+1.6*e[3],
                            scale*.020*(1+.035*e[4]+.07*abs(dz))]
                else:
                    mark = [325+e[2],320-(z-pad)*980+e[3],26+e[4]]
            stamp = t+delay
            data[name].append(dict(stamp=stamp,mode="auto",fast=fast,
                blade=[u,v-scale*pad] if not j else None,ball=mark))
        if step%10==0 and end=="time":
            now[0] = t
            bus = session.follower.bus
            bus.values["Present_Position"] = session.cart.raw_from_q(q.tolist()+[0.])
            rows = {k:[x for x in seq if x["stamp"]<=t-.008][-12:] for k,seq in data.items()}
            try:
                row = trial.cycle(rows,t+.050)
            except EndTrial as exc:
                end = str(exc)
                drive.clear()
                target = q.copy()
            else:
                issued = np.array(row["issued"][:5])
                if trial.active is not None and active is None:
                    active = t
                if first is None and np.max(abs(issued-nominal))>np.deg2rad(.15):
                    first = t
                drive.append((t+lag+.010,issued))
        while drive and drive[0][0]<=t:
            target = drive.popleft()[1]
        delta = target-q
        q += np.where(abs(delta)>np.deg2rad(dead),np.clip(delta,-speed*period,speed*period),0.)
        last,pad = pad,arm.pose(q)[0,2]-origin
        if moved is None and pad>.001:
            moved = t
        if t>=release:
            dz -= gravity*period
            z += dz*period
            if z<=pad:
                vel = (pad-last)/period
                if impact is None:
                    impact = t
                    closing_speed = round(float(vel),4)
                dz = vel+bounce*max(0.,vel-dz)
                z = pad
                rises.append(round(float(1000*max(0.,dz)**2/(2*gravity)),1))
                if rises[-1]<12 or len(rises)>=8:
                    break
    def lead(stamp):
        return None if stamp is None or impact is None else round(1000*(impact-stamp))
    return dict(first_ms=lead(first),lift_ms=lead(moved),release_ms=lead(active),up_m_s=closing_speed,
                false_start=active is not None and active<release,
                rise_mm=rises,band=sum(120<=x<=200 for x in rises),
                updates=trial.drop.player.model.n,end=end),trial


def summary(rows):
    def median(values):
        a = [v for v in values if v is not None]
        return round(float(np.median(a)),1) if a else None
    report = {}
    for role in rows[0]:
        values = [r[role] for r in rows]
        diff = [r[role]["band"]-r["hold"]["band"] for r in rows]
        report[role] = dict(triggered=sum(v["release_ms"] is not None for v in values),
            upward_at_contact=sum(v["up_m_s"]>.01 for v in values),
            early_lift=sum((v["lift_ms"] or 0)>0 for v in values),
            median_command_lead_ms=median(v["first_ms"] for v in values),
            first_rise_mm=median(v["rise_mm"][0] for v in values),
            band=sum(v["band"] for v in values),false_starts=sum(v["false_start"] for v in values),
            wins=sum(d>0 for d in diff),losses=sum(d<0 for d in diff))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=91300)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--out",type=Path,default=Path("runs/desk/score.json"))
    args = parser.parse_args()
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    result = {}
    for case in CASES:
        rows = [{role:simulate(model,arm,i,case,role)[0] for role in MODES}
                for i in range(args.start,args.start+args.count)]
        report = summary(rows)
        print(case,report,flush=True)
        result[case] = dict(summary=report,rows=rows)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(dict(start=args.start,cases=result),allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
