"""Inert camera prefix. Never accept or send active proposals here."""
from dataclasses import asdict
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import wrist_entry106_panel as panel
from .wrist_entry106_panel import fit,trial,play,previous,ROOT,delivery
from . import release_optics_images as images, ready_transfer85_queue as queue

OUT=ROOT/"hands.json.gz"
PLAN=ROOT/"HAND.md"
SCENES=("still","copy","drop")
roles=("frozen","previous")


def policy(key,w,params):
    if key=="previous":
        return play.player(previous.player("frozen"),params,np.zeros(3))
    return panel.Skill(key,w,params).start()


def issue(obs,first,actor):
    decision=actor.predict(obs)
    if decision.enabled:
        return dict(time=obs.time,late=bool(first is not None and obs.time>=first),
                    new=bool(getattr(actor.vision,"used",None)))
    assert not decision.ended and not any(decision.change)
    actor.accept(trial.s.stream.Receipt(tuple(obs.ref),obs.time+.007602,False,True,False,False,True))


def trial_prefix(x,k,camera,cfg,w,params,label):
    camera.case=label
    world=trial.rig.Court(x,k,np.zeros(3),**cfg)
    sensor=trial.rig.Attached(queue.Latest(camera))
    first=None
    actors={key:policy(key,w,params) for key in roles}
    triggers=dict.fromkeys(roles)
    log=[]
    zero=np.zeros((1,5))
    dense=world.start
    for j in range(13):
        blocks=sensor.step(dense)
        q=tuple(x[:5]+np.r_[0.,np.rint(world.offset[0]),0.]*trial.s.session.TICK)
        true_ref=tuple(x[:5])
        now=float(dense[-1,0])
        obs=trial.s.stream.Observation(now,None,q,true_ref,true_ref,None,sensor.blade,
                               blocks,False,False,True)
        log.append(dict(t=now,frames=[asdict(f) for f in blocks],q=list(q),ref=list(true_ref),
                        blade=sensor.blade))
        for key,agent in actors.items():
            if triggers[key] is None:
                triggers[key]=issue(obs,first,agent)
        if all(triggers.values()) or j==12:
            break
        dense=world.step(zero,dense=True)[0]
        if label=="drop" and first is None:
            candidate=dense[dense[:,trial.c.CLOSING]>0,0]
            if len(candidate):
                first=float(candidate[0])
    return dict(first=first,log=log,triggers=triggers)


def replay(row,w,params):
    out={}
    for key in roles:
        a=policy(key,w,params)
        out[key]=None
        for r in row["log"]:
            blocks=tuple(trial.s.stream.Frame(**d) for d in r["frames"])
            obs=trial.s.stream.Observation(r["t"],None,tuple(r["q"]),tuple(r["ref"]),tuple(r["ref"]),
                     None,r["blade"],blocks,False,False,True)
            result=issue(obs,row["first"],a)
            if result:
                out[key]=result
                break
    assert row["triggers"]==out


def main():
    import cv2
    cv2.setNumThreads(1)
    tick=process_time()
    files=panel.fileset()|{PLAN,Path(__file__),Path(images.__file__),Path(images.dc.__file__),
                          Path(images.cam.__file__),Path(queue.__file__)}
    w=fit.prior(files)
    params=previous.previous.app.weights()[1]
    rows=[]
    for h in (0,160):
        panel.inputs(files,h)
        p,k,_,cfg=previous.source(0,h)
        _,camera,_=play.practice.prepare("mjpg-same",0)
        for scene in SCENES:
            group=[trial_prefix(x,k,camera(j),cfg,w,params,scene) for j,x in enumerate(p)]
            for j,r in enumerate(group):
                replay(r,w,params)
                rows.append(dict(r,height=h,scene=scene,j=j))
            print(h,scene,[(key,sum(bool(r["triggers"][key]) for r in group))
                    for key in roles],round(process_time()-tick,2),flush=True)
    delivery.store(OUT,dict(rows=rows,pins=delivery.pins(files),cpu=process_time()-tick))


if __name__=="__main__":
    main()
