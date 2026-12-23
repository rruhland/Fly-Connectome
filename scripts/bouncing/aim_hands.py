"""Tilted camera release challenges with matched hand motion. No hardware."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_aim import axes, inclination, reframe
from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_desk import blade_reference
from scripts.continual.bounce_edge import Edge
from scripts.continual.bounce_scene import IDENTITY
from .carry_audit import displacement, exposures
from .exposure_score import Exposure
from .grip_pixels import hands
from .palette_score import wrist_frame
from .plate_score import BODIES
from .ready_views import LightTrack

DROPS = ("fall","open","follow","alone")
CARRIED = ("hold","tremor","slow","fast","ease","lurch","plunge","dash","brake")


def run(seed,case,patches,background,*,comparison=None,roll=13.):
    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,background=background)
    cam.roll = rng.uniform(-2.,2.)
    render = cam.render
    angle = -roll if seed%4<2 else roll
    matrix = cv2.getRotationMatrix2D(tuple(cam.origin),angle,1.)
    def rotated(*args):
        return cv2.warpAffine(render(*args),matrix,(640,480),borderMode=cv2.BORDER_REPLICATE)
    cam.render = rotated
    frames = []
    for i in range(3):
        c,m = contest_face(rotated(cam.origin,[],cam.light,i))
        frames.append(dict(blade=c,shape=m))
    try:
        ref = blade_reference(frames)
    except ValueError:
        return None
    change = axes(ref,inclination(ref,frames))
    timing = []
    if comparison is None:
        trials = dict(prior=Edge(ref,timing=timing),aligned=Edge(ref,timing=timing),
                      guarded=Boundary(ref,timing,"guarded"))
    else:
        trials = comparison(ref,timing)
    sensor = np.random.default_rng(seed+542)
    bg = np.full((480,640,3),(62,69,75),np.uint8)
    delta = sensor.uniform(-.036,.003)
    clock = np.linspace(-cam.shutter,0.,9)
    tint = sensor.uniform(.9,1.1,3)
    gain = sensor.uniform(.55,1.1)
    wrist = LightTrack()
    result = {}
    for i,(t,frame,ball,_,_) in enumerate(exposures(cam,rng,seed,case,patches)):
        stamp = t+delta
        offsets = [displacement(case,stamp+dt) for dt in clock]
        origin = np.array([320.,106.])+sensor.normal(0.,1.2,2)
        centers = origin+np.outer(1000*np.array(offsets),[0.,1.])
        light = gain*(cam.change if stamp>=0. else 1.)
        image = wrist_frame(bg,cam.color,centers,27,light,tint,np.roll(cam.noise,23*i,axis=0))
        other = wrist.locate(stamp,image)
        timing.append([stamp,stamp+.001] if other is not None else None)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        raw = dict(ball=ball,blade=contest_face(frame)[0],transform=IDENTITY)
        adjusted = reframe(raw,change)
        for k,detector in trials.items():
            if detector.released:
                continue
            marks = raw if k=="prior" else adjusted
            detector.frame = t,gray,marks["transform"]
            detector.color = frame
            if hasattr(detector,"wrist_color"):
                detector.wrist_color = image
            detector.observe(t,marks["ball"],other,marks["blade"])
            if detector.released:
                result[k] = round(1000*t)
        if len(result)==len(trials):
            break
    return result


def score(first,count,case,patches,bg):
    rows = [run(i,case,patches,bg) for i in range(first,first+count)]
    samples = [r for r in rows if r is not None]
    for key in ("prior","aligned","guarded"):
        found = [r[key] for r in samples if key in r]
        yield dict(case=case,method=key,n=count,acquired=len(samples),started=len(found),
                   added=sum(key in r and "prior" not in r for r in samples),
                   lost=sum(key not in r and "prior" in r for r in samples),
                   premature=sum(t<0 for t in found))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=24)
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--hands",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("cases",nargs="+",choices=DROPS+CARRIED)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    patches = hands(a.hands)
    bg = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    rows = [row for case in a.cases for row in score(a.first,a.count,case,patches,bg)]
    with a.out.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
