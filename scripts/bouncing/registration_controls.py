"""Negative controls for the real desk detectors on moving views, offline."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_desk import blade_reference,red_face
from scripts.continual.bounce_perspective import Relight
from scripts.continual.bounce_scene import Scene
from .desk import Desk,DeskFrames
from .ready_views import PersistentStreak,LightTrack
from .registration_audit import turn
from .scene_score import background


def held(seed,case,wall=None):
    """Turn the table camera under an already acquired motionless ball."""
    rng = np.random.default_rng(seed)
    fps = 30 if seed%2 else 20
    x,y = rng.integers([320,332],[460,386])
    r = int(rng.integers(17,25))
    z = int(y-r*rng.uniform(8.,11.))
    base = background(seed)
    if wall is not None:
        base[:275] = wall[:275]
    cameras = dict(prior=Scene(),relative=Relight())
    tables = {k:[] for k in cameras}
    changes = {k:[] for k in cameras}
    ball = PersistentStreak()
    wrist = LightTrack()
    data = []
    focal = rng.uniform(345.,700.)
    step = np.array([rng.uniform(-70.,70.),rng.uniform(-28.,45.)])
    roll = rng.uniform(-6.,6.)
    exposure = rng.choice([.48,.7,1.,1.55])
    tint = rng.uniform(.88,1.1,3)
    wrist_frame = background(seed+1344)
    cv2.circle(wrist_frame,(328,136),29,(27,126,245),-1)
    noise = rng.normal(0.,3.,base.shape[:2]).astype(np.int16)
    offset = rng.uniform(-.02,.02)
    for i in range(-12,10):
        t = 1.+i/fps
        a = np.clip((t-1.)/(.12 if seed%3 else .02),0.,1.)
        camera = turn(a*roll,a*step,1.,focal)
        # The nearer ball and blade can shift separately from background
        # texture during a camera translation. No true offsets enter vision.
        drift = a*np.array([4.,14.]) if case=="near" else np.zeros(2)
        frame = base.copy()
        blade = tuple(np.rint([x,y]+drift).astype(int))
        cv2.ellipse(frame,blade,(round(3.8*r),r),5,0,360,(22,28,163),-1)
        if i>=-9:
            center = tuple(np.rint([x,z]+1.16*drift).astype(int))
            cv2.circle(frame,center,r,(23,129,242),-1)
        if case=="screen" and a:
            frame[52:215,373:612] = rng.integers(0,256,(163,239,3),dtype=np.uint8)
        lut = np.clip(np.arange(256)[:,None]*tint*(1.+a*(exposure-1.)),0,255).astype(np.uint8)
        frame = cv2.LUT(frame,lut.reshape(256,1,3))
        frame = cv2.warpPerspective(frame,camera,(640,480),borderMode=cv2.BORDER_REPLICATE)
        grain = np.roll(noise,i*39,axis=0)
        frame = cv2.GaussianBlur(cv2.add(frame,cv2.merge([grain]*3),dtype=cv2.CV_8U),(5,5),1.)
        if case=="cover" and 0.<t-1.<.18:
            frame.fill(0)
        tip,shape = red_face(frame)
        mark = ball.locate(t,frame)
        for k,vision in cameras.items():
            reg = vision.observe(frame,mark,tip,shape)
            row = dict(stamp=t,registered=reg,processed=t+.007,native=True,mode="auto",fast=False)
            (changes[k] if i<-9 else tables[k]).append(row)
        data.append(dict(stamp=t+offset,processed=t+offset+.002,mode="auto",fast=False,
                         ball=wrist.locate(t+offset,wrist_frame)))
    result = {}
    for k in cameras:
        refs = [r["registered"] for r in changes[k]]
        try:
            ref = blade_reference(refs)
        except ValueError:
            result[k] = "no_blade"
            continue
        rig = Desk(None,0.,ref,False,scene=refs[-1]["scene"])
        frames = DeskFrames(ref,0.)
        frames.use_pause()
        status = "no_hold"
        for now in np.arange(.5,1.55,1/30):
            read = dict(table=[r for r in tables[k] if r["processed"]<=now],
                        arm=[r for r in data if r["processed"]<=now])
            if rig.changed(read,waiting=True):
                status = "reacquire"
                break
            for t,_,blade,_,pair in frames.take(read,now):
                frames.track.observe(t,*pair,blade)
            if frames.track.released:
                status = "trigger"
                break
            if frames.locked(now):
                status = "held"
        result[k] = status
    return result


if __name__=="__main__":
    from collections import Counter
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=16)
    cli.add_argument("--background",type=Path)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    wall = None if not a.background else np.load(a.background,allow_pickle=False)[0,:,:,::-1]
    for case in ("turn","near","screen","cover"):
        rows = [held(i,case,wall) for i in range(a.first,a.first+a.count)]
        print(case,json.dumps({k:dict(Counter(r[k] for r in rows)) for k in rows[0]}),flush=True)
