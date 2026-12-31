"""Closed loop practice on multiple arm responses. Every offer starts at the same world pose."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import joint_clock87_panel as trial, ready_transfer85_queue as queue
from .joint_clock87_panel import rig,c,app,delivery,play

ROOT=Path("artifacts/cl2090_measured_posture")
PLAN=ROOT/"PROTOCOL.md"
COUNT=64
TRAIN=209000
ARMS=rig.body.bodies()
POSITIONS=np.array([[0,0,0],*[np.multiply(sign,z) for z in
            ([0,7,7],[0,15,15],[6,6,6],[10,10,10],[12,0,12]) for sign in (-1,1)]])


def installations(base,i,offers,challenge=False):
    rng=np.random.default_rng([base,i])
    rand=rng.uniform
    severity=rand(.56,1.)
    draw=play.practice.bank.generate(base*13+i,1,offers,severity,challenge)
    p=draw.params[0].copy()
    p[:,116]+=rand(-.009,.009)
    p[:,119]+=rand(-.055,.055)
    p[:,117]+=rand(-.030,.040)
    k=draw.kernels[0]
    # Challengers use a withheld law, or the other half of the omitted bodies.
    actuator=i%4
    if actuator in (0,1):
        law=None
        delay=None
        if challenge and actuator==1:
            k=play.practice.bank.prior.kernels()[2]
    else:
        index=41+rng.integers(0,5)+(5 if challenge else 0)
        key=("coupled" if i%8==2 else f"omit_{index}") if challenge else f"omit_{index}"
        law=ARMS[key]
        delay=rand(.006,.013) if not challenge else rand(.007,.019)
    attachment=rand()
    if attachment<.20:
        tool="desk_pitch"
    elif attachment<.32:
        tool="mild" if challenge else "rigid"
    else:
        tool="legacy"
    mechanics=dict(law=law,delay=delay,tool=tool)
    s=play.sample.dev.cameras
    shutter=rand(.016,.032)
    side=replace(s.SIDE,age_s=rand(.028,.061),shutter_s=shutter,process_s=.00481,
           skip_probability=rand(.035,.14),noise_px=rand(.32,1.15),
           drop_probability=rand(.0,.046),jitter_s=rand(.0001,.002))
    wrist=replace(s.WRIST,age_s=rand(.031,.06),shutter_s=rand(.016,.032),
           drop_probability=rand(.0,.048),jitter_s=rand(.0001,.002))
    lenses=replace(s.optics.Rig(),table_f=rand(537.,586.),wrist_f=rand(228.,265.),
           table_at=(rand(.46,.52),rand(-.071,-.022),rand(.137,.169)),
           wrist_aim=(rand(-.034,.034),1.,rand(.396,.540)))
    def camera(j):
        return queue.Latest(s.Cameras(base*1000+12*i+j,mode="proxy",side=side,wrist=wrist,
                                      rig=lenses))
    return p,k,camera,mechanics


def observations(row,received,center):
    signal=play.deflection(row["log"],received)
    if signal is None:
        return
    t,q,ref=row["log"][0][:3]
    measured=np.rint((np.asarray(q)-center)/c.STEP)[1:4]
    intent=np.rint((np.asarray(ref)-center)/c.STEP)[1:4]
    closing,ratio,quality=received.arcs[0][:3]
    return [*map(float,signal),*map(float,(closing,ratio,quality)),*measured.tolist(),*intent.tolist()]


def record(row,features):
    return dict(evidence=features,score=row["combined"],active=row["active"],strong=row["combined50"],
                issued=row["issued"],measured=row["measured"],end=row["end"],coast=row["coast"],
                encounters=len(row["clearance"]),command=row["command"])


def train(i,params):
    t=process_time()
    p,k,view,mechanics=installations(TRAIN,i,4)
    groups=[]
    # Independent motion updates, no transfer of results between candidate arms.
    with trial.exchange(mechanics["delay"]):
        for target in POSITIONS:
            ctrl=play.live.prior.player("curve")
            history=[]
            for j,x in enumerate(p):
                player=play.player(ctrl,params,target)
                row,received=trial.play_one(x,k,view(j),target,mechanics,player)
                measurement=observations(row,received,p[0,:5])
                ctrl.update(received)
                history.append(record(row,measurement))
            groups.append(history)
    return dict(i=i,groups=groups,cpu=process_time()-t)


def sources():
    return rig.sources()|{PLAN,Path(__file__),Path(trial.__file__),Path(app.__file__),
                  Path(queue.__file__),Path(app.learned.__file__),app.learned.OUT}


def run(start,step):
    _,params=app.weights()
    files=sources()
    pins=delivery.pins(files)
    t=process_time()
    for i in range(start,COUNT,step):
        file=ROOT/f"practice-{i}.json.gz"
        if file.exists():
            assert delivery.read(file)["pins"]==pins
            continue
        data=train(i,params)
        scores=np.array([[r["score"] for r in g] for g in data["groups"]])
        delivery.store(file,dict(**data,pins=pins))
        print(i,scores[0].sum(),scores.sum(axis=1).max(),round(process_time()-t,1),flush=True)


if __name__=="__main__":
    run(*map(int,sys.argv[1:]))
