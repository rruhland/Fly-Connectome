"""Exercise both camera detectors on changed colors, occlusion and negatives."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np

from scripts.continual.bounce_palette import spots
from scripts.continual.bounce_desk import red_face,blade_reference
from scripts.continual.bounce_perspective import Relight
from .desk import DeskFrames,Desk
from .palette_score import COLORS,wrist_frame
from .ready_views import LightTrack,PersistentStreak
from .registration_audit import turn
from .scene_score import background


def trials(seed,case,photos=None):
    """Only the scorer sees the true centers. All marks come from pixels."""
    rng = np.random.default_rng(seed)
    if photos is None:
        table = background(seed)
        wrist = np.full_like(table,(65,62,74))
    else:
        table,wrist = photos
    name = tuple(COLORS)[seed%4]
    color = np.array(COLORS[name],np.float32)
    other = np.array(COLORS[tuple(COLORS)[(seed+1)%4]],np.float32)
    fps = 20 if seed%8<4 else 30
    x,y = rng.integers([330,340],[470,390])
    r = int(rng.integers(17,25))
    z = int(y-r*rng.uniform(8.,11.))
    u,v = rng.integers([250,80],[370,175])
    a = int(rng.integers(21,32))
    delay = rng.uniform(-.018,.018)
    gain = rng.uniform(.5,1.05,2)
    change = rng.choice([.52,1.,1.34])
    tint = rng.uniform(.87,1.13,(2,3))
    noise = rng.normal(0.,3.,table.shape[:2]).astype(np.int16)
    trackers = PersistentStreak(),LightTrack()
    reg = Relight()
    data = dict(table=[],arm=[])
    refs = []
    for i in range(-13,8):
        for j,(key,frame,p,q,radius) in enumerate((("table",table,x,z,r),("arm",wrist,u,v,a))):
            if j and i<-10:
                continue
            stamp = 1.+i/fps+(delay if j else 0.)
            t = stamp-1.
            frame = frame.copy()
            if not j:
                cv2.ellipse(frame,(x,y),(round(r*3.8),r),4.,0,360,(22,29,166),-1)
            centers = []
            visible = i>=-10 and case!="empty" and not (case=="alone" and j)
            if visible:
                tau = np.maximum(0.,np.linspace(t-.86/fps,t,10))
                fall = case in ("fall","finger","different","alone") or (case=="glare" and not j)
                distance = 4.905*tau**2 if fall else .09*tau if case=="lower" else np.zeros_like(tau)
                if case=="wrist" and j and t>0.:
                    distance += .035
                centers = np.column_stack((np.full(len(tau),p),q+distance*radius/.020))
                centers += rng.normal(0.,.65,2)
            light = gain[j]*(change if t>0. else 1.)
            shade = other if case=="different" and j else color
            frame = wrist_frame(frame,shade,centers,radius,light,tint[j],np.roll(noise,23*i,axis=0))
            if case=="finger" and t<=0. and visible:
                cv2.rectangle(frame,(p-radius//2,q-2*radius),(p+radius//2,q-int(.54*radius)),(100,145,185),-1)
            if case=="turn" and not j and t>0.:
                matrix = turn(3.,[45.,24.],1.,445.)
                frame = cv2.warpPerspective(frame,matrix,(640,480),borderMode=cv2.BORDER_REPLICATE)
            ball = trackers[j].locate(stamp,frame)
            row = dict(stamp=stamp,processed=stamp+(.002 if j else .007),native=True,
                       mode="auto",fast=False,ball=ball,spots=spots(frame))
            if not j:
                row["registered"] = reg.observe(frame,ball,*red_face(frame))
                if i<-10:
                    refs.append(row["registered"])
                    continue
            data[key].append(row)
    try:
        ref = blade_reference(refs)
    except ValueError:
        return name,"no_blade"
    rig = Desk(None,0.,ref,False,scene=refs[-1]["scene"])
    frames = DeskFrames(ref,0.)
    frames.use_pause()
    locked = False
    for now in np.arange(.50,1.39,1/30):
        read = {k:[r for r in rows if r["processed"]<=now] for k,rows in data.items()}
        if rig.changed(read,waiting=True):
            return name,"changed"
        for t,_,blade,_,pair in frames.take(read,now):
            frames.track.observe(t,*pair,blade)
        if frames.track.released:
            if now<1.:
                return name,"early"
            if case in ("fall","finger"):
                return name,"before" if now<1.+np.sqrt((.02*(y-z)/r-.026)/4.905) else "late"
            return name,"false"
        locked |= frames.locked(now)
    return name,"held" if locked else "unseen"


def latency(folder):
    images = [np.ascontiguousarray(im[:,:,::-1]) for p in sorted(folder.glob("*.npy"))
              for im in np.load(p,allow_pickle=False)]
    times = []
    for image in images*12:
        start = time.perf_counter()
        spots(image)
        times.append((time.perf_counter()-start)*1000)
    return np.round(np.percentile(times,[50,95,99]),3).tolist()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases",nargs="+",choices=("empty","alone","different","glare","wrist","lower",
                                               "turn","hold","fall","finger","latency"))
    cli.add_argument("--first",type=int,default=142200)
    cli.add_argument("--count",type=int,default=16)
    cli.add_argument("--background",type=Path)
    cli.add_argument("--folder",type=Path,default=Path("runs/visibility/held"))
    args = cli.parse_args()
    cv2.setNumThreads(1)
    photos = None
    if args.background:
        photos = [np.ascontiguousarray(im[:,:,::-1]) for im in np.load(args.background,allow_pickle=False)]
    for case in args.cases:
        if case=="latency":
            print("p50 p95 p99 ms",latency(args.folder))
            continue
        results = [trials(i,case,photos) for i in range(args.first,args.first+args.count)]
        print(case,json.dumps(Counter(state for _,state in results)),flush=True)
