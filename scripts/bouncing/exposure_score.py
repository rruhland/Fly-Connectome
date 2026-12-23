"""Desk 14. Closed-loop rendered table exposures on the offline fake bus."""
import argparse
from collections import deque
from functools import partial
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_desk import blade_reference, red_face
from scripts.continual.bounce_exposure import ExposureClock
from .desk import DeskFrames
from .desk_pixels import scene
from .equilibrium_score import CHANGED, LOADS, TRANSFER, panel
from .plate_score import DT, RELEASE, RADIUS
from .ready_views import LightTrack, Streak
from .residual_score import prepare, record
from .stroke_score import Snapshot, BUDGETS


def expose(frame,centers,r,color):
    """Average the silhouettes over the shutter interval, clipped by the sensor."""
    xy = np.rint(centers).astype(np.int32)
    x,y = np.maximum(0,xy.min(axis=0)-r-1)
    u,v = np.minimum(frame.shape[1::-1],xy.max(axis=0)+r+2)
    if x>=u or y>=v:
        return
    alpha = np.zeros((v-y,u-x),np.uint8)
    layer = np.empty_like(alpha)
    for point in xy-[x,y]:
        layer.fill(0)
        cv2.circle(layer,point,r,1,-1)
        alpha += layer
    patch = frame[y:v,x:u]
    patch[:] = np.clip(patch+(color-patch)*(alpha.astype(np.float32)/len(xy))[:,:,None],0,255)


class Exposure(Snapshot):
    """Raster table view, independent wrist detections and actual command feedback.

    All projections, shutter history and scoring live on the evaluator side.
    The fake bus player receives only the measured marks and their timestamps.
    """
    def __init__(self,body,rng,*,tracker=LightTrack,background=None,budget=None,wrist_blur=False,
                 face=red_face):
        super().__init__(body,rng,budget=budget or BUDGETS["native"])
        self.face = face
        self.tracker = tracker()
        self.background = scene(rng) if background is None else background
        self.shutter = rng.uniform(.65,.99)/body.fps
        self.history = deque(maxlen=round(self.shutter/DT))
        self.wrist = deque(maxlen=self.history.maxlen) if wrist_blur else None
        self.ball_r = round(self.scale*RADIUS)
        self.roll = rng.uniform(-14.,14.)
        self.light = rng.uniform(.47,1.05)
        self.change = rng.choice([.52,1.,1.,1.32])
        self.color = np.array([rng.uniform(17,43),rng.uniform(109,157),rng.uniform(208,255)],np.float32)
        self.tint = rng.uniform(.90,1.10,3)
        self.noise = rng.normal(0.,3.,self.background.shape[:2]).astype(np.int16)
        self.stats = dict(frames=0,good=0,wrong=0,missing=0,blade=0,held=0,locked=0)
        self.reference = None
        refs = []
        for i in range(3):
            image = self.render(self.origin,[],self.light,i)
            blade,shape = self.face(image)
            refs.append(dict(blade=blade,shape=shape))
        try:
            self.reference = blade_reference(refs)
        except ValueError:
            pass

    def render(self,blade,centers,light,i):
        frame = self.background.copy()
        cv2.ellipse(frame,tuple(np.rint(blade).astype(int)),(round(self.r),round(.28*self.r)),
                    self.roll,0,360,(24,28,173),-1)
        if len(centers):
            expose(frame,centers,self.ball_r,self.color)
        lut = np.clip(np.arange(256)[:,None]*self.tint*light,0,255).astype(np.uint8)
        frame = cv2.LUT(frame,lut.reshape(256,1,3))
        grain = np.roll(self.noise,i*23,axis=0)
        frame = cv2.add(frame,cv2.merge([grain]*3),dtype=cv2.CV_8U)
        return cv2.GaussianBlur(frame,(5,5),1.15)

    def expected_center(self,points):
        return points.mean(axis=0)

    def capture(self,t,w):
        # Use both independent clocks and the same frame losses as Camera.
        # Recovery in the shared rig sends an absent ball after scoring ends.
        if w.ball[2]>1. or self.reference is None:
            if self.reference is not None:
                super().capture(t,w)
            return
        center = self.ball_center(w.ball)
        self.history.append(center)
        pending = self.times[0]<=t
        arm = self.times[1]<=t
        if self.wrist is not None:
            self.wrist.append((w.ball-w.blade)[1:]*[900.,-1000.])
        super().capture(t,w)
        if arm and self.wrist is not None:
            mark = self.rows["arm"][-1]["ball"]
            if mark is not None:
                mark[:2] = mark[:2]+(np.mean(self.wrist,axis=0)-self.wrist[-1])
        if not pending:
            return
        row = self.rows["table"][-1]
        points = np.asarray(self.history)
        if row["ball"] is None:
            points = np.empty((0,2))
        light = self.light*(self.change if t>=RELEASE else 1.)
        frame = self.render(row["blade"],points,light,round(t/DT))
        row["blade"],row["shape"] = self.face(frame)
        mark = row["ball"] = self.tracker.locate(row["stamp"],frame)
        if not len(points):
            return
        good = mark is not None and np.linalg.norm(mark[:2]-self.expected_center(points))<.5*self.ball_r
        s = self.stats
        if t<RELEASE:
            s["held"] += 1
            s["locked"] += int(good)
        elif not w.events:
            s["frames"] += 1
            s["good"] += int(good)
            s["missing"] += int(mark is None)
            s["wrong"] += int(mark is not None and not good)
            s["blade"] += int(row["blade"] is not None)


def evaluate(first,count,*,transfer=False,background=None,roles=None,trackers=None,profiles=None,
             clocks=None,wrist_blur=False,numeric=False,detectors=None,placement=None,
             adjust=None,outcome=None,initial=None,waiting=None,faces=None,history=None,fixture=None):
    cv2.setNumThreads(1)
    roles = roles or dict(relative="pan")
    trackers = trackers or {}
    current = {}

    def cameras(k,weight):
        def create(body,rng):
            if numeric:
                cam = Snapshot(body,rng,budget=BUDGETS["native"])
            else:
                cam = Exposure(body,rng,background=background,wrist_blur=wrist_blur,
                               face=(faces or {}).get(k,red_face),
                               tracker=trackers.get(k,LightTrack))
            if placement is not None:
                placement(cam,k)
            current[k] = cam
            return cam
        return create

    def acquire(t,k):
        if not numeric and current[k].reference is not None:
            t.frames = DeskFrames(current[k].reference,t.start)
        t.frames.use_pause()
        if detectors and k in detectors:
            t.frames.track = detectors[k](t.frames.track.blade)
        if clocks and k in clocks:
            t.drop.clock = clocks[k]()
        if waiting is not None:
            waiting(t,k)

    def configure(t,k):
        prepare(t,k if k in ("frozen","broken","cold") else "relative",
                timing=True,recheck=True,conditional=True)
        if adjust is not None:
            adjust(t,k)

    def save(t,k,r):
        record(t,k,r)
        r.update(seeing={} if numeric else current[k].stats,
                 acquired=numeric or current[k].reference is not None,
                 cue=t.frames.track.cue,at=round((t.active-RELEASE)*1000) if t.active is not None else None)
        if outcome is not None:
            outcome(t,k,r)

    return panel(first,count,transfer=transfer,roles=roles,trim_only=True,profiles=profiles,initial=initial,
                 camera_factories=cameras,stroke=configure,record=save,acquire=acquire,history=history,
                 fixture=fixture)


def negatives(first,count,background=None,*,previous=LightTrack,candidate=Streak):
    """Compare release decisions on shared rendered no-drop sequences."""
    from .onset_controls import motion
    from .plate_score import BODIES
    cv2.setNumThreads(1)
    result = {}
    for case in ("hold","empty","move","shake","arc","tremor","vanish"):
        totals = dict(draws=count,acquired=0,prior=0,local=0)
        for seed in range(first,first+count):
            body = BODIES["bright" if seed%2 else "room"]
            rng = np.random.default_rng(seed)
            cam = Exposure(body,rng,background=background)
            if cam.reference is None:
                continue
            totals["acquired"] += 1
            trackers = dict(prior=previous(),local=candidate())
            views = {k:DeskFrames(cam.reference,0.) for k in trackers}
            for state in views.values():
                state.use_pause()
            for i,t in enumerate(np.arange(.55,1.45,1/body.fps)):
                z = .216-motion(t,case)
                y = 10.*(case=="shake" and 1.<=t<1.2)
                xy = cam.origin+[0.,y-z*cam.scale]+rng.normal(0.,1.3,2)
                empty = case=="empty" or (case=="vanish" and t>=1.)
                light = cam.light*(cam.change if t>=1. else 1.)
                frame = cam.render(cam.origin+[0.,y]+rng.normal(0.,1.,2),[] if empty else [xy],light,i)
                blade = red_face(frame)[0]
                wrist = None if empty else [320.,322-1000*z,27.]
                for k,tracker in trackers.items():
                    state = views[k].track
                    state.observe(t,tracker.locate(t,frame),wrist,blade)
            for k,v in views.items():
                totals[k] += int(v.track.released)
        result[case] = totals
        print(case,totals,flush=True)
    return result


def study(first,count,name,*,transfer=False,background=None):
    if name=="negatives":
        return negatives(first,count,background)
    roles = dict(prior="pan",center="pan",relative="pan")
    clocks = dict(relative=ExposureClock)
    numeric = name in ("numeric","slow")
    profiles = None
    if numeric:
        del roles["center"]
        if name=="slow":
            profiles = (dict(wrist=TRANSFER["wrist"],weak=CHANGED["weak"]) if transfer else
                        dict(wrist=LOADS["wrist"],partial=LOADS["partial"]))
    if name=="phase":
        roles.update(full="pan")
        clocks["full"] = partial(ExposureClock,1.)
    if name=="controls":
        roles.update(fresh="pan",broken="pan",frozen="pan_frozen",reset="reset",
                     cold="pan_cold",hold="hold")
        clocks.update({k:ExposureClock for k in roles if k not in ("prior","center")})
    trackers = {k:Streak for k in roles if k!="prior"}
    result = evaluate(first,count,background=background,transfer=transfer,roles=roles,
                      trackers=trackers,clocks=clocks,wrist_blur=name!="phase",
                      numeric=numeric,profiles=profiles)
    result.update(study=name,room=background is not None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("negatives","phase","confirm","controls","numeric","slow"))
    parser.add_argument("--first",type=int,required=True)
    parser.add_argument("--count",type=int,required=True)
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--background",type=Path,help="Optional local two-view RGB array")
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    if a.count<1:
        parser.error("Expected positive count")
    if a.background and a.study in ("numeric","slow"):
        parser.error("Numeric studies do not render images")
    image = None
    if a.background:
        image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    data = study(a.first,a.count,a.study,transfer=a.transfer,background=image)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
