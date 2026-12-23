"""Challenge candidate drops with and without a moving hand in the table view."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_carry import Carry, coupled
from scripts.continual.bounce_onset import Pause
from scripts.continual.bounce_rim import rim_face
from scripts.continual.bounce_scene import IDENTITY
from .exposure_score import Exposure
from .grip_pixels import hands, fingers, place
from .plate_score import BODIES
from .ready_views import PersistentStreak


CASES = ("slow","fast","ease","lurch","hold","tremor","fall","open","follow","alone")


def displacement(case,t):
    t = max(0.,t)
    if case=="ease":
        a = min(1.,t/.28)
        return .055*a*a*(3.-2.*a)
    if case=="lurch":
        return .055*min(1.,t/.16)**2
    if case=="plunge":
        return .11*min(1.,t/.17)**2
    if case=="dash":
        return .55*min(.18,t)
    if case=="brake":
        return .06*min(1.,t/.09)
    if case=="tremor":
        return .003*np.sin(8*np.pi*t)
    if case in ("slow","fast"):
        return (.13 if case=="slow" else .26)*t
    return 0. if case=="hold" else 4.905*t*t


def run(seed,case,patches,background,*,detectors=None):
    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,background=background,face=rim_face)
    if cam.reference is None:
        return None
    if detectors is None:
        prior = Pause(cam.reference,firm=True)
        candidate = Carry(cam.reference)
    else:
        prior,candidate = (f(cam.reference) for f in detectors)
    actuated = [None,None]
    for t,frame,mark,wrist,blade in exposures(cam,rng,seed,case,patches):
        candidate.frame = t,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),IDENTITY
        if hasattr(candidate,"color"):
            candidate.color = frame
        if detectors is not None:
            prior.frame = candidate.frame
        for j,detector in enumerate((prior,candidate)):
            if not detector.released:
                detector.observe(t,mark,wrist,blade)
                if detector.released:
                    actuated[j] = round(t*1000)
        if candidate.released and prior.released:
            break
    if hasattr(candidate,"edges"):
        return actuated,candidate.edges,candidate.cue
    return actuated,candidate.events if detectors is None else candidate.checks


def exposures(cam,rng,seed,case,patches):
    """Stream the same synthetic hand and ball through different release detectors."""
    patch = patches[(seed//2)%len(patches)] if patches else fingers(seed)
    tracker = PersistentStreak()
    fps = cam.body.fps
    phase = rng.uniform(0.,1/fps)
    roll = rng.uniform(-14.,14.)
    clock = np.linspace(-cam.shutter,0.,9)
    for i in range(-round(.44*fps),round(.36*fps)):
        t = i/fps+phase
        if case in ("fall","follow","open","alone") and t>.205:
            break
        offsets = np.array([displacement(case,t+dt) for dt in clock])
        wrist = [320.,106+1000*offsets.mean()+rng.normal(0.,1.25),27.]
        moving = offsets
        if case=="fall":
            moving = np.zeros_like(offsets)
        elif case=="open":
            moving = -.28*np.maximum(0.,clock+t)
        elif case=="follow":
            moving = np.minimum(.019,.20*np.maximum(0.,clock+t))
        origin = cam.origin+[0.,-.216*cam.scale]+rng.normal(0.,.85,2)
        bg = cam.background
        if case!="alone":
            cam.background = bg.copy()
            center = origin+[0.,cam.scale*moving.mean()]+rng.normal(0.,.7,2)
            place(cam.background,patch,center,cam.ball_r,turn=roll,smear=cam.scale*np.ptp(moving))
        points = origin+np.outer(offsets*cam.scale,[0.,1.])
        light = cam.light*(cam.change if t>=0. else 1.)
        frame = cam.render(cam.origin+rng.normal(0.,1.,2), points,light,i)
        cam.background = bg
        blade = rim_face(frame)[0]
        mark = tracker.locate(t,frame)
        yield t,frame,mark,wrist,blade


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases",nargs="+",choices=CASES+("plunge","brake","dash"))
    compare = cli.add_mutually_exclusive_group()
    compare.add_argument("--detach",action="store_true",help="Compare Carry and Detach on identical images")
    compare.add_argument("--front",choices=("relative","blur","context","retreat"),
                         help="Compare Detach with early color evidence on identical images")
    cli.add_argument("--background",type=Path)
    cli.add_argument("--folder",type=Path)
    cli.add_argument("--first",type=int,default=159000)
    cli.add_argument("--count",type=int,default=48)
    cli.add_argument("--out",type=Path)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    patches = hands(a.folder)
    print("Local patches",len(patches),flush=True)
    bg = None if a.background is None else np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    scores = {}
    detectors = None
    if a.detach:
        from scripts.continual.bounce_detach import Detach, separate
        detectors = Carry,Detach
    if a.front:
        from functools import partial
        from scripts.continual.bounce_detach import Detach
        from scripts.continual.bounce_edge import Edge
        detectors = Detach,partial(Edge,mode=a.front)
    for case in a.cases:
        rows = [run(i,case,patches,bg,detectors=detectors) for i in range(a.first,a.first+a.count)]
        scores[case] = rows
        trials = [x for x in rows if x is not None]
        if a.front:
            pairs = [t for t,_,_ in trials]
            print(case,dict(acquired=len(trials),prior=sum(u is not None for u,v in pairs),
                            candidate=sum(v is not None for u,v in pairs),
                            gained=sum(u is None and v is not None for u,v in pairs),
                            lost=sum(u is not None and v is None for u,v in pairs),
                            earlier=sum(u is not None and v is not None and v<u for u,v in pairs),
                            edge=sum(cue=="edge" for _,_,cue in trials)),flush=True)
            continue
        events = [row for _,records in trials for row in records]
        counts = (dict(checked=len(events),separated=sum(map(separate,events))) if a.detach else
                  dict(observed=len(events),rejected=sum(map(coupled,events))))
        print(case,dict(acquired=len(trials),prior=sum(t[0] is not None for t,_ in trials),
                        candidate=sum(t[1] is not None for t,_ in trials),**counts),flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(scores,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
