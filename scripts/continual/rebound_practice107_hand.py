"""Rendered fixed-camera and attached-camera observations. Stop at the first cue."""
from dataclasses import asdict
from math import cos, tau
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import wrist_entry106_hand as inert, rebound_practice107_panel as panel
from .rebound_practice107_panel import ROOT,trial,play,source,screen,fast,delivery
from .wrist_entry106_hand import images,queue,issue

PLAN=ROOT/"HAND.md"
OUT=ROOT/"hands.json.gz"
SCENES=(*inert.SCENES,"dip")


def challenge(amplitude):
    original=images.Hand.scene
    def frame_at(hand,t,frame):
        ball,shape=original(hand,t,frame)
        if hand.case!="copy":
            return ball,shape
        pos=min(1.,max(t/.6,0.))
        gap=.5*(1.-cos(tau*pos))*amplitude
        y=hand.center-gap*images.dc.UP
        u=y-ball
        return y,[(a+u,b+u,r) for a,b,r in shape]
    return frame_at


def test(x,k,camera,cfg,w,params,scene):
    camera.case="copy" if scene=="dip" else scene
    world=trial.rig.Court(x,k,np.zeros(3),**cfg)
    sensor=trial.rig.Attached(queue.Latest(camera))
    first=None
    actor=panel.Skill(w,"fixed").session(params)
    log=[]
    dense=world.start
    fixed=x[:5]
    for j in range(19):
        frames=sensor.step(dense)
        q=fixed+np.r_[0.,np.rint(world.offset[0]),0.]*trial.s.session.TICK
        obs=trial.s.stream.Observation(float(dense[-1,0]),None,tuple(q),tuple(fixed),tuple(fixed),
                          None,sensor.blade,frames,False,False,True)
        log.append(dict(t=obs.time,q=list(q),ref=list(fixed),blade=sensor.blade,
                     frames=[asdict(f) for f in frames]))
        trigger=issue(obs,first,actor)
        if trigger or j==18:
            break
        dense=world.step(np.zeros((1,5)),dense=True)[0]
        if first is None and scene=="drop":
            t=dense[dense[:,trial.c.CLOSING]>0,0]
            if len(t):
                first=float(t[0])
    return dict(first=first,log=log,trigger=trigger)


def verify(row,w,params):
    actor=panel.Skill(w,"fixed").session(params)
    for j,r in enumerate(row["log"]):
        frames=tuple(trial.s.stream.Frame(**d) for d in r["frames"])
        obs=trial.s.stream.Observation(r["t"],None,tuple(r["q"]),tuple(r["ref"]),tuple(r["ref"]),
                     None,r["blade"],frames,False,False,True)
        result=issue(obs,row["first"],actor)
        if result:
            assert j+1==len(row["log"])
            break
    assert result==row["trigger"]


def run():
    import cv2
    cv2.setNumThreads(1)
    t=process_time()
    files=panel.fileset()|{PLAN,Path(__file__),Path(images.__file__),Path(inert.__file__),
             Path(images.dc.__file__),Path(images.cam.__file__),Path(queue.__file__)}
    w=screen.load()[0]
    params=fast.base.app.weights()[1]
    rows=[]
    for h in panel.H:
        p,k,_,cfg=source.source(0,h)
        _,camera,_=play.practice.prepare("mjpg-same",0)
        for scene in SCENES:
            use=challenge(.135+h*.001) if scene=="dip" else images.Hand.scene
            with patch.object(images.Hand,"scene",use):
                group=[test(x,k,camera(j),cfg,w,params,scene) for j,x in enumerate(p)]
            for j,r in enumerate(group):
                verify(r,w,params)
                rows.append(dict(r,height=h,scene=scene,j=j))
            print(h,scene,sum(bool(r["trigger"]) for r in group),round(process_time()-t,2),flush=True)
    delivery.store(OUT,dict(rows=rows,pins=delivery.pins(files),cpu=process_time()-t))


if __name__=="__main__":
    run()
