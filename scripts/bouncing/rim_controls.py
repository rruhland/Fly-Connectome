"""Check release decisions against held and hand-carried balls on a cluttered desk."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_desk import blade_reference, red_face
from scripts.continual.bounce_onset import Pause
from scripts.continual.bounce_rim import rim_face
from .exposure_score import Exposure
from .plate_score import BODIES
from .ready_views import PersistentStreak

CASES = ("hold","empty","vanish","shake","lower","tremor","fast","fall")


def run(seed, case, background=None):
    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,background=background)
    faces = red_face,rim_face
    states = []
    for face in faces:
        refs = []
        for i in range(3):
            blade,shape = face(cam.render(cam.origin,[],cam.light,i))
            refs.append(dict(blade=blade,shape=shape))
        try:
            states.append(Pause(blade_reference(refs),firm=True))
        except ValueError:
            states.append(None)
    if not any(states):
        return [None,None]
    tracker = PersistentStreak()
    fps = cam.body.fps
    phase = rng.uniform(0.,1/fps)
    for i in range(-round(.43*fps),round(.34*fps)):
        t = i/fps+phase
        if case=="fall" and t>.205:
            break
        z = .216
        if case=="fall":
            z -= 4.905*max(0.,t)**2
        elif case in ("lower","fast"):
            z -= max(0.,t)*(.13 if case=="lower" else .26)
        elif case=="tremor":
            z -= .003*np.sin(t*8*np.pi)
        shift = 11. if case=="shake" and 0<=t<.2 else 0.
        center = cam.origin+[0.,shift-z*cam.scale]+rng.normal(0.,1.25,2)
        empty = case=="empty" or (case=="vanish" and t>=0.)
        light = cam.light*(cam.change if t>=0. else 1.)
        frame = cam.render(cam.origin+[0.,shift]+rng.normal(0.,1.,2),
                           [] if empty else [center],light,i)
        wrist = None if empty else [320.,322-1000*z+rng.normal(0.,1.25),27.]
        ball = tracker.locate(t,frame)
        for state,face in zip(states,faces,strict=True):
            if state and not state.released:
                state.observe(t,ball,wrist,face(frame)[0])
    return [None if state is None else state.released for state in states]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases",nargs="+",choices=CASES)
    cli.add_argument("--background",type=Path)
    cli.add_argument("--first",type=int,default=158000)
    cli.add_argument("--count",type=int,default=48)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    background = None
    if a.background:
        background = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    for case in a.cases:
        rows = [run(i,case,background) for i in range(a.first,a.first+a.count)]
        results = dict(acquired=[sum(x is not None for x in role) for role in zip(*rows)],
                       activated=[sum(bool(x) for x in role) for role in zip(*rows)],
                       additional=sum(bool(y) and not x for x,y in rows),
                       lost=sum(bool(x) and not y for x,y in rows))
        print(case,json.dumps(results),flush=True)


if __name__=="__main__":
    main()
