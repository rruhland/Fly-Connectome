"""Offline fake-bus motion after a held ball moves without a release."""
import argparse
from collections import deque
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_advance import Advance, opening_ticks
from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_coupling import Coupling
from .advance_fit import models
from .aim_hands import CARRIED
from .cadence_score import Comparison as Timing, experiment
from .carry_audit import displacement
from .equilibrium_score import LOADS, PROFILES
from .grip_pixels import fingers, hands, place
from .plate_score import DT, RELEASE
from .sluggish_score import wrist_drives


class Carried:
    """Prescribe the held ball only. The simulated drive still moves the blade."""
    def __init__(self,world,case):
        if case not in CARRIED:
            raise ValueError("Expected a held motion")
        self.world = world
        self.case = case
        self.start = None
        self.peak = self.wrist = self.rise = 0.
        self.gap = np.inf

    def advance(self,t,q):
        w = self.world
        if self.start is None:
            # The guide sets release height during the first camera capture.
            self.start = w.ball.copy()
        elapsed = t-RELEASE
        distance = displacement(self.case,min(.36,elapsed))
        before = w.ball[2]
        w.ball[2] = self.start[2]-distance
        w.v[:] = [0.,0.,(w.ball[2]-before)/DT]
        w.blade,w.normal = w.pose(q)
        self.peak = max(self.peak,float(np.linalg.norm(w.blade)))
        self.rise = max(self.rise,float(w.blade[2]))
        self.wrist = max(self.wrist,abs(float(q[3]-w.home[3])))
        self.gap = min(self.gap,float((w.ball-w.blade)@w.normal)-.026)
        if elapsed>=.8:
            w.finished = "carried"

    def metrics(self):
        return dict(case=self.case,peak_mm=round(1000*self.peak,2),
                    rise_mm=round(1000*self.rise,2),wrist_deg=round(np.degrees(self.wrist),3),
                    gap_mm=round(1000*self.gap,2))


def drives():
    wrists = wrist_drives({30})
    return dict(closest=wrists["closest_30"],gap=wrists["gap_30"],
                bright=PROFILES["bright"],partial=LOADS["partial"])


class Comparison(Timing):
    def __init__(self,clocks,transfer,mode,*,patches,ticks):
        super().__init__(clocks,transfer,"timing")
        self.patches,self.ticks = patches,ticks
        self.roles = dict.fromkeys(("prior","relative","guarded","contour"),"pan")
        hz = int(mode[-2:])
        self.regime = dict.fromkeys(self.roles,(hz,hz,0))
        self.paths = {}
        self.seeds = {}

    def history(self,memory,weights):
        # Independent first attempts. No false start trains the next draw.
        self.previous.clear()
        memory.update(dict.fromkeys(memory))
        weights.update(dict.fromkeys(weights,0.))

    def fixture(self,k,begin,index,body,counts):
        self.seeds[k] = begin+index
        return super().fixture(k,begin,index,body,counts)

    release = False

    def vary_world(self,cam,k):
        super().vary_world(cam,k)
        setup = self.setups[k]
        seed = self.seeds[k]
        case = CARRIED[seed%len(CARRIED)]
        w = setup.world
        if not self.release:
            path = self.paths[k] = Carried(w,case)
            w.advance = path.advance
        rng = np.random.default_rng(seed+911)
        patch = self.patches[rng.integers(len(self.patches))] if self.patches else fingers(seed)
        turn = rng.uniform(-14.,14.)
        centers = deque(maxlen=cam.history.maxlen)
        capture,render = cam.capture,cam.render
        held = np.zeros(3)

        def record(t,world):
            if world.ball[2]<1.:
                point = world.ball
                if self.release and t>RELEASE:
                    point = held.copy()
                    dt = t-RELEASE
                    point[2] += (0.,.28*dt,-min(.019,.20*dt))[seed%3]
                elif self.release:
                    held[:] = point
                centers.append(setup.image(point))
            capture(t,world)

        def hand(blade,points,light,i):
            if not centers or w.ball[2]>=1. or (self.release and i*DT-RELEASE>.2):
                return render(blade,points,light,i)
            bg = cam.background
            cam.background = bg.copy()
            try:
                samples = np.asarray(centers)
                place(cam.background,patch,samples.mean(axis=0),cam.ball_r,
                      turn=turn,smear=np.ptp(samples[:,1]))
                return render(blade,points,light,i)
            finally:
                cam.background = bg

        cam.capture = record
        cam.grip_render = hand

    def prepare(self,cam,k):
        super().prepare(cam,k)
        self.rigs[k].wrist_color = True

    def waiting(self,t,k):
        super().waiting(t,k)
        f = t.frames
        if k=="guarded":
            f.carry = f.track = Boundary(f.track.blade,f.wrist_times,"guarded")
        if k=="contour":
            f.carry = f.track = Coupling(f.track.blade,f.wrist_times,"contour")

    def configure(self,t,k):
        super().configure(t,k)
        if k!="prior" and t.pitch_projection is not None:
            # Stress the largest supported previous second increment.
            t.pitch_projection = Advance(t.pitch_projection,t.window,"predict",
                                         ticks=self.ticks,previous=np.deg2rad(1.75))

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r.update(self.paths[k].metrics())
        r["vetoes"] = len(getattr(t.frames.track,"challenges",[]))
        if r["hits"]:
            raise ValueError("A prescribed trajectory created a released contact")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=("held20","held30","drawn20","drawn30"),required=True)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=9)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--hands",type=Path,default=Path("runs/visibility/held"))
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected positive count")
    image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    ticks = opening_ticks(models(a.folder/"drops"))
    patches = hands(a.hands) if a.study.startswith("held") else []
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study,
                        comparison=partial(Comparison,patches=patches,ticks=ticks),
                        profiles=drives())
    result.update(ticks=ticks,patches=len(patches))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")
