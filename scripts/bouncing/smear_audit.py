"""Evaluate extra cues on rendered ball drops and carried-ball challenges."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_edge import Edge
from scripts.continual.bounce_rim import rim_face
from scripts.continual.bounce_scene import IDENTITY
from scripts.continual.bounce_smear import Smear
from .carry_audit import displacement,exposures
from .exposure_score import Exposure
from .grip_pixels import hands
from .palette_score import wrist_frame
from .plate_score import BODIES
from .ready_views import LightTrack

RULES = ("dual","fast","single","flank","veto","guard","check","screen")
LOCAL = ("gap","wide","free","strict")
BOUNDARY = ("paired","separate","loose","guarded")

def run(seed,case,patches,background,*,local=False,mask=False,static=False,boundary=False):
    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,background=background,face=rim_face)
    if cam.reference is None:
        return None
    wrist = LightTrack()
    timing = []
    trials = {"prior":Edge(cam.reference,timing=timing)}
    if boundary:
        from scripts.continual.bounce_cadence import Boundary
        trials.update({k:Boundary(cam.reference,timing,k) for k in BOUNDARY})
    elif local:
        from scripts.continual.bounce_crescent import Fall
        trials.update({k:Fall(cam.reference,timing,k) for k in LOCAL})
    else:
        trials.update({k:Smear(cam.reference,timing,k) for k in RULES})
    sensor = np.random.default_rng(seed+542)
    bg = np.full((480,640,3),(62,69,75),np.uint8)
    delta = sensor.uniform(-.036,.003)
    clock = np.linspace(-cam.shutter,0.,9)
    tint = sensor.uniform(.9,1.1,3)
    gain = sensor.uniform(.55,1.1)
    results = {}
    table_case = "hold" if static else case
    for i,(t,frame,ball,_,blade) in enumerate(exposures(cam,rng,seed,table_case,patches)):
        if mask and t>=.045:
            ball = None
        stamp = t+delta
        offsets = np.array([displacement(case,stamp+dt) for dt in clock])
        origin = np.array([320.,106.])+sensor.normal(0.,1.2,2)
        centers = origin+np.outer(1000*offsets,[0.,1.])
        light = gain*(cam.change if stamp>=0. else 1.)
        image = wrist_frame(bg,cam.color,centers,27,light,tint,np.roll(cam.noise,23*i,axis=0))
        other = wrist.locate(stamp,image)
        timing.append([stamp,stamp+.001] if other is not None else None)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        for k,detector in trials.items():
            if detector.released:
                continue
            detector.frame = t,gray,IDENTITY
            detector.color = frame
            if hasattr(detector,"wrist_color"):
                detector.wrist_color = image
            detector.observe(t,ball,other,blade)
            if detector.released:
                results[k] = round(t*1000),detector.cue
        if len(results)==len(trials):
            break
    return results


def score(seed,count,case,patches,bg,*,local=False,mask=False,static=False,boundary=False):
    rows = [run(i,case,patches,bg,local=local,mask=mask,static=static,boundary=boundary)
            for i in range(seed,seed+count)]
    samples = [r for r in rows if r is not None]
    cue = "boundary" if boundary else "local" if local else "smear"
    for key in ("prior",*(BOUNDARY if boundary else LOCAL if local else RULES)):
        found = [r[key] for r in samples if key in r]
        yield dict(case=case,method=key,n=count,acquired=len(samples),started=len(found),
                   added=sum(key in r and "prior" not in r for r in samples),
                   lost=sum(key not in r and "prior" in r for r in samples),
                   earlier=sum(key in r and "prior" in r and r[key][0]<r["prior"][0] for r in samples),
                   **{cue:sum(c==cue for t,c in found)},
                   premature=sum(t<0 for t,c in found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,required=True)
    parser.add_argument("--count",type=int,default=32)
    parser.add_argument("--background",type=Path)
    parser.add_argument("--hands",type=Path)
    rules = parser.add_mutually_exclusive_group()
    rules.add_argument("--local",action="store_true",help="Compare local color displacement rules")
    rules.add_argument("--boundary",action="store_true",help="Compare paired lower boundary motion")
    parser.add_argument("--mask",action="store_true",help="Hide table marks after 45 ms, retain pixels")
    parser.add_argument("--static",action="store_true",help="Move the wrist image only")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("cases",nargs="+")
    a = parser.parse_args()
    cv2.setNumThreads(1)
    patches = hands(a.hands)
    bg = None if not a.background else np.ascontiguousarray(
        np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    rows = []
    for name in a.cases:
        for r in score(a.first,a.count,name,patches,bg,local=a.local,mask=a.mask,static=a.static,
                       boundary=a.boundary):
            rows.append(r)
            print(*r.values(),flush=True)
    with a.out.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
