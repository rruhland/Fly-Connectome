"""Desk 16. Lateral escape diagnostics. Only the simulated plant sees interventions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_exposure import ExposureClock
from scripts.continual.bounce_drift import Drift, displacement, early_drift
from scripts.continual.bounce_follow import rising
from scripts.continual.bounce_guide import guide
from scripts.continual.bounce_pitch import PITCH
from scripts.continual.bounce_body import vector
from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER
from .exposure_score import evaluate
from .guide_score import place
from .plate_score import RELEASE
from .pitch_score import assisted
from .ready_views import PersistentStreak

PLANT = ("relative","pitch","roll","mount","flat","slide","spin")
TRIM = ("prior","relative","early","reference","reduce","weak")


def install(t,mode):
    """Test pitch centering after direct joint control on the fake bus."""
    if mode=="prior":
        return
    choose = t.choose
    origin = None
    seen = False

    def correct(q,ref):
        nonlocal origin,seen
        a = choose(q,ref)
        if t.active is None or t.lift_range is None:
            return a
        if origin is None:
            origin = vector(q)
        seen = seen or rising(t.samples)
        if not seen and mode!="early":
            return a
        tilt = (ref-t.home if mode=="reference" else q-origin)[PITCH].sum()
        # Negative displacement lifts this SO-101 pose and rotates the face.
        excess = max(0.,-tilt-np.deg2rad(1.))
        if not excess or not np.any(a[PITCH]):
            return a
        room = t.equilibrium.room(np.deg2rad(.6))
        step = np.minimum(.8*t.stride[PITCH],np.deg2rad(1.75))
        limit = np.minimum(step,t.limits[PITCH,1]-ref[PITCH])
        limit = np.minimum(limit,np.maximum(0.,room-(ref-t.home)[PITCH]))
        if mode=="reduce":
            limit = np.minimum(limit,np.maximum(0.,a[PITCH]*t.stride[PITCH]))
        angle = a[PITCH]*t.stride[PITCH]
        angle = np.minimum(limit,angle+excess*(.08 if mode=="weak" else .25))
        a[PITCH] = angle/t.stride[PITCH]
        return a
    t.choose = correct


class Sessions:
    """Hold grip and bearing across drops. Each role gets its own public feedback."""
    def __init__(self,count,*,fps=None,shuffle=False):
        self.count,self.fps,self.shuffle = count,fps,shuffle
        self.index = Counter()
        self.history = {}
        self.reset = {}
        self.angle = {}
        self.selection = {}

    def placement(self,camera,k):
        i = self.index[k]
        self.index[k] += 1
        if i%self.count==0:
            self.history[k] = Drift()
        radius = camera.r
        if self.fps:
            height = .23 if self.fps==20 else .20
            place(camera,k,offsets={},heights={k:height},spread=.0325)
            if camera.reference is None or guide(camera.reference,height) is None:
                radius = None
            else:
                radius = camera.reference[2]
        offset = self.history[k].offset()
        if k=="wrong":
            offset *= -1
        elif k=="prior":
            offset = 0.
        elif k=="last":
            values = self.history[k].values
            offset = float(np.clip(-(values[-1] or 0.),-.30,.30)) if values else 0.
        if radius is None:
            radius,offset = 0.,0.
        self.selection[k] = offset
        capture = camera.capture

        def start(t,world):
            assert t==0.
            camera.capture = capture
            if i%self.count==0 or self.shuffle:
                self.reset[k] = world.mount.copy()
                self.angle[k] = camera.horizontal.copy()
            world.mount = self.reset[k].copy()
            world.blade,world.normal = world.pose(world.home)
            camera.horizontal = self.angle[k].copy()
            # Simulated human follows the cue with the same original lateral error.
            world.ball[:2] += camera.horizontal*(offset*radius/camera.scale)
            return capture(t,world)
        camera.capture = start

    def outcome(self,t,k,r):
        value = displacement(t.samples,t.marks,t.active,t.frames.track.blade)
        r.update(drift=value,suggestion=self.selection[k])
        self.history[k].observe(value)


def forecast(t,k,r):
    """Score the first prediction against the second crossing, including misses."""
    guess = early_drift(t.samples,t.marks,t.active,t.frames.track.blade)
    r.update(crossing=None,lead=None)
    if guess is None:
        return
    sampled,r["crossing"] = guess
    second = r["hits"][1]["ms"] if len(r["hits"])>=2 else r["end_ms"]
    r["lead"] = second-round(1000*(sampled-RELEASE))


def change_plant(camera,role):
    """Run each counterfactual in closed loop with its own observations."""
    if role=="relative":
        return
    capture = camera.capture

    def start(t,world):
        assert t==0.
        camera.capture = capture
        original = world.pose
        if role=="mount":
            world.mount.fill(0.)
        elif role=="spin":
            world.spin.fill(0.)
        def pose(q):
            center,n = original(q)
            if role=="slide":
                center[:2] = 0.
            elif role=="flat":
                n = np.array([0.,0.,1.])
            elif role in ("pitch","roll"):
                axes = slice(1,4) if role=="pitch" else 4
                level = q.copy()
                level[axes] = world.home[axes]
                n = original(level)[1]
            return center,n
        world.pose = pose
        world.blade,world.normal = pose(world.home)
        return capture(t,world)

    camera.capture = start


def report(result):
    profiles = {**CHANGED,**TRANSFER} if result["transfer"] else {**LOADS,**PROFILES}
    if result["study"]=="forecast":
        for name,case in result["cases"].items():
            queue = round(1000*(.010+profiles[name].lag))
            for row in case["rows"]:
                for r in row.values():
                    r["after_queue"] = None if r["lead"] is None else r["lead"]-queue
    for k,score in result["summary"].items():
        rows = [r[k] for case in result["cases"].values() for r in case["rows"]]
        def med(x):
            return float(np.median(x)) if x else None
        score["edge_after"] = [sum(r["end"]=="edge" and min(4,len(r["hits"]))==n for r in rows)
                               for n in range(5)]
        score["four"] = sum(len(r["hits"])>=4 for r in rows)
        score["assisted"] = sum(len(assisted(r)) for r in rows)
        if result["study"]=="forecast":
            def group(r):
                if r["lead"] is None:
                    return "missing"
                if r["lead"]<=0:
                    return "late"
                return "wide" if abs(r["crossing"])>=.5 else "near"
            score["forecast"] = {}
            for label in ("wide","near","missing","late"):
                g = [r for r in rows if group(r)==label]
                score["forecast"][label] = dict(
                    n=len(g),edge=sum(r["end"]=="edge" and len(r["hits"])<3 for r in g),
                    lead=med([r["lead"] for r in g if r["lead"] is not None]),
                    after_queue=med([r["after_queue"] for r in g if r["after_queue"] is not None]),
                    early=sum(r["lead"] is not None and r["lead"]>=80 for r in g))
        score["radial"] = [med([r["hits"][j]["radial"] for r in rows if len(r["hits"])>j])
                           for j in range(3)]
        score["tilt"] = [med([r["hits"][j]["tilt"] for r in rows if len(r["hits"])>j])
                         for j in range(3)]
    return result


def experiment(name,first,count,*,transfer=False,slow=False,background=None,fps=None):
    if fps and name in ("plant","trim"):
        raise ValueError("Plant and trim diagnostics use numeric inputs")
    profiles = None
    if slow:
        profiles = (dict(wrist=TRANSFER["wrist"],weak=CHANGED["weak"]) if transfer else
                    dict(wrist=LOADS["wrist"],partial=LOADS["partial"]))
    if fps:
        groups = {**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES}
        profiles = {k:b for k,b in groups.items() if b.fps==fps}
    outcome = adjust = None
    if name=="plant":
        roles = dict.fromkeys(PLANT,"pan")
        placement = change_plant
    elif name in ("drift","shuffle"):
        # The older equilibrium panel reserves "reverse" for a different
        # encoder correction. All four arms must use identical motor code.
        roles = dict.fromkeys(("prior","relative","wrong","last"),"pan")
        sessions = Sessions(count,fps=fps,shuffle=name=="shuffle")
        placement,outcome = sessions.placement,sessions.outcome
    elif name=="forecast":
        roles = dict(relative="pan",frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold")
        def placement(camera,k):
            if fps:
                place(camera,k,offsets={},heights={k:.23 if fps==20 else .20},spread=.0325)
        outcome = forecast
    elif name=="trim":
        roles = dict.fromkeys(TRIM,"pan")
        placement = None
        adjust = install
    else:
        raise ValueError("Unknown experiment")
    result = evaluate(first,count,transfer=transfer,background=background,roles=roles,
                      profiles=profiles,wrist_blur=True,numeric=fps is None,placement=placement,
                      outcome=outcome,adjust=adjust,
                      clocks=dict.fromkeys(roles,ExposureClock),trackers=dict.fromkeys(roles,PersistentStreak))
    result.update(study=name,slow=slow,fps=fps,room=background is not None)
    return report(result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",choices=("plant","drift","shuffle","trim","forecast"))
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,required=True)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--slow",action="store_true")
    cli.add_argument("--fps",type=int,choices=(20,30))
    cli.add_argument("--background",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1 or (a.background and not a.fps) or (a.slow and a.fps):
        cli.error("Need a positive count and either numeric or rendered inputs")
    image = None
    if a.background:
        image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    result = experiment(a.study,a.first,a.count,transfer=a.transfer,slow=a.slow,
                        background=image,fps=a.fps)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
