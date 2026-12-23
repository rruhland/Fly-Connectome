"""Desk 15. Release height and visual clutter on matched offline drives."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_exposure import ExposureClock
from scripts.continual.bounce_guide import guide
from scripts.continual.bounce_quiet import Quiet
from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER
from .exposure_score import evaluate, negatives
from .ready_views import Streak, PersistentStreak
from .travel_score import initial_timing


def archived_clearance(folder):
    """Monocular estimate on the six Desk 13 release windows, in mm."""
    windows = {"observed":[737,1136],"fall":[807,868],"litmarks":[3078,3134]}
    estimates = []
    for name,indices in windows.items():
        rows = [json.loads(s) for s in (folder/(name+".jsonl")).read_text().splitlines()]
        table = [r[2:4] for r in rows if r[0]=="table"]
        for i in indices:
            pairs = [(blade[1]-ball[1],ball[2]) for blade,ball in table[i-5:i+1]
                     if blade is not None and ball is not None and ball[2]>0]
            if not pairs:
                continue
            gap,radius = np.median(pairs,axis=0)
            estimates.append(dict(source=name,index=i,marks=len(pairs),
                                  clearance_mm=round(20*gap/radius-26)))
    return estimates


def place(camera,role,*,offsets,heights,spread):
    """Vary the simulated human release only. No change to controller inputs."""
    contact = camera.capture

    def start(t,world):
        assert t==0.
        camera.capture = contact
        if role in offsets:
            world.ball[2] += offsets[role]
        elif role in heights and camera.reference is not None:
            target = guide(camera.reference,heights[role])
            if target is not None:
                # Same hand-error quantile as the original uniform 17–23.5 cm.
                error = (world.ball[2]-.026-.2025)/.0325
                world.ball[2] = (camera.origin[1]-target[1])/camera.scale+spread*error
        return contact(t,world)

    camera.capture = start


def stress(first,count):
    from .onset_controls import CASES, controls, onset
    result = {}
    for case in CASES:
        rows = [onset(controls(s,case),[405,375,82],extra=Quiet) for s in range(first,first+count)]
        result[case] = {k:sum(r[k] is not None for r in rows) for k in ("firm","extra")}
    return result


def experiment(name,first,count,*,transfer=False,background=None,fps=20,numeric=False,spread=.015):
    if name=="stress":
        return stress(first,count)
    if name=="negatives":
        return negatives(first,count,background,previous=Streak,candidate=PersistentStreak)
    groups = {**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES}
    profiles = {k:b for k,b in groups.items() if b.fps==fps}
    roles = dict(prior="pan",relative="pan")
    offsets,heights,detectors = {},{},{}
    old = {"prior"}
    if name=="pilot":
        roles.update(quiet="pan",local="pan")
        old.add("quiet")
        detectors.update(relative=Quiet,quiet=Quiet)
    if name=="height":
        roles.update(small="pan",large="pan")
        old.clear()
        offsets.update(relative=.04,small=.02,large=.06)
    if name in ("guide","short"):
        roles.update(low="pan",local="pan")
        heights.update(relative=.23,low=.20)
        if name=="short":
            offsets.update(prior=-.085,local=-.085)
    if name=="controls":
        roles.update(fresh="pan",frozen="pan_frozen",broken="pan",cold="pan_cold",
                     hold="hold",reset="reset")
        heights = dict.fromkeys(roles,.23 if fps==20 else .20)
    placement = partial(place,offsets=offsets,heights=heights,spread=spread) if offsets or heights else None
    if heights and numeric:
        raise ValueError("Guide requires image measurements")
    result = evaluate(first,count,background=background,transfer=transfer,roles=roles,
                      profiles=profiles,wrist_blur=True,numeric=numeric,placement=placement,
                      trackers={k:Streak if k in old else PersistentStreak for k in roles},
                      clocks=dict.fromkeys(roles,ExposureClock),detectors=detectors)
    result.update(study=name,room=background is not None,fps=fps,numeric=numeric,
                  spread=spread if heights else None)
    for k in roles:
        timing = Counter()
        for profile,case in result["cases"].items():
            for row in case["rows"]:
                r = row[k]
                timing[initial_timing(r,profiles[profile]) if r["acquired"] else "no_blade"] += 1
        result["summary"][k]["timing"] = dict(timing)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("pilot","height","guide","short","clutter","stress",
                                         "negatives","controls"))
    parser.add_argument("--first",type=int,required=True)
    parser.add_argument("--count",type=int,required=True)
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--fps",type=int,choices=(20,30),default=20)
    parser.add_argument("--spread",type=float,default=.015)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--numeric",action="store_true")
    source.add_argument("--background",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    if a.count<1 or not 0<=a.spread<=.05:
        parser.error("Expected positive count and 0–50 mm spread in metres")
    bg = None
    if a.background:
        bg = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    result = experiment(a.study,a.first,a.count,transfer=a.transfer,background=bg,
                        fps=a.fps,spread=a.spread,numeric=a.numeric)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
