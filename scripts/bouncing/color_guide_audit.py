"""Simulate a hand following the ring, including partial visibility at the wrist edge."""
import argparse
from collections import Counter

import cv2
import numpy as np

from scripts.continual.bounce_color_guide import ColorGuide
from scripts.continual.bounce_guide import guide
from scripts.continual.bounce_palette import spots
from .desk import DeskFrames
from .palette_score import COLORS,wrist_frame
from .ready_views import LightTrack,PersistentStreak


def run(seed,case):
    rng = np.random.default_rng(seed)
    fps = 20 if seed%8<4 else 30
    color = np.array(tuple(COLORS.values())[seed%4],np.float32)
    blade = [380.,375.,76.]
    ring = guide(blade,.23 if fps==20 else .20)
    frames = DeskFrames(blade,0.)
    frames.use_pause()
    view = frames.preview = ColorGuide(ring,blade)
    base = np.full((480,640,3),64,np.uint8)
    table = base.copy()
    cv2.ellipse(table,(380,375),(76,25),3.,0,360,(24,28,173),-1)
    noise = rng.normal(0.,3.,base.shape[:2]).astype(np.int16)
    gain = rng.uniform(.48,1.07,2)
    change = rng.choice([.65,1.,1.2])
    tint = rng.uniform(.9,1.1,(2,3))
    detectors = PersistentStreak(),LightTrack()
    duration = rng.uniform(.12,.48)
    gap = rng.uniform(.06,.18)
    skew = rng.uniform(-.016,.016)
    initial = ring[1]+rng.uniform(-17,17)
    edge = rng.uniform(-21.,8.)
    travel = 0.
    start = release = np.inf
    locked = False
    samples,marks = [],[]
    data = dict(table=[],arm=[])
    for i in range(1,round(2.1*fps)):
        for j,(key,image,radius) in enumerate((("table",table,20),("arm",base,27))):
            stamp = i/fps+(skew if j else 0.)
            times = np.linspace(stamp-.85/fps,stamp,10)
            u = np.clip((times-start)/duration,0.,1.)
            motion = travel*u*u*(3.-2.*u)+4905*np.maximum(0.,times-release)**2
            centers = np.column_stack((np.full(10,320 if j else 380),
                                       edge+1.35*motion if j else initial+motion))
            centers += rng.normal(0.,.75,2)
            if case=="absent" and j:
                centers = []
            frame = wrist_frame(image,color,centers,radius,gain[j]*(change if stamp>start else 1.),
                                tint[j],np.roll(noise,i*17,axis=0))
            data[key].append(dict(stamp=stamp,mode="auto",fast=False,blade=blade[:2],
                                  ball=detectors[j].locate(stamp,frame),spots=spots(frame)))
        now = i/fps+.02
        for t,_,face,_,pair in frames.take(data,now):
            samples.append(dict(stamp=t,sampled=now))
            marks.append((face,*pair))
            frames.track.observe(t,*pair,face)
        if frames.track.released:
            return "false" if now<release else "fall"
        locked = frames.locked(now)
        if view.update(samples,marks,locked):
            start = now+gap
            travel = view.ring[1]-initial
        if locked and now>start+duration and case=="drop" and not np.isfinite(release):
            release = now+.15
        if now>release+.19:
            return "miss"
    if view.changed is None:
        return "no_change"
    return "held" if locked else "waiting"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=("absent","hold","drop"))
    parser.add_argument("--first",type=int,default=154400)
    parser.add_argument("--count",type=int,default=48)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(Counter(run(i,args.case) for i in range(args.first,args.first+args.count)))
