"""Desk 17. Compare pitch compensation, inverse updates and readout offline."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_clearance import Clearance, Contrast, PITCH, eligible
from scripts.continual.bounce_exposure import ExposureClock
from .checkpoint import read
from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER
from .exposure_score import evaluate
from .guide_score import place
from .load_score import changes
from .pitch_score import assisted
from .ready_views import PersistentStreak
from .residual_score import divergence
from .travel_score import initial_timing


def recorded(data):
    """Measure support on archived active exchanges without fitting a controller."""
    active = data["active"]
    rows = [row for row in data["exchanges"] if active is not None and row["sampled"]>=active]
    counts = Counter()
    for i,row in enumerate(rows):
        start = np.asarray(row["q"][1:4])
        step = np.subtract(row["issued"][1:4],row["ref"][1:4])
        for end in rows[i+1:i+23]:
            travel = np.asarray(end["q"][1:4])-start
            moved = abs(travel)>np.deg2rad(.13)
            counts["pairs"] += len(travel)
            counts["active"] += int(np.count_nonzero(abs(step)>np.deg2rad(.13)))
            counts["moved"] += int(moved.sum())
            counts["aligned"] += int(np.count_nonzero(moved & (step*travel>0)))
    return dict(exchanges=len(rows),**counts)


def install(t,mode):
    if t.lift_range is None:
        return
    correct = Clearance(mode=mode)
    t.clearance = correct
    choose,ack = t.choose,t.acknowledge

    def adjust(q,ref):
        action = choose(q,ref)
        if t.active is None:
            return action
        room = t.equilibrium.room(np.deg2rad(.6))
        stride = t.stride[PITCH]
        step = np.minimum(.8,np.deg2rad(1.75)/stride)
        offset = (ref-t.home)[PITCH]
        lower = np.maximum(t.limits[PITCH,0]-ref[PITCH],-np.deg2rad(8.)-offset)
        upper = np.minimum(t.limits[PITCH,1]-ref[PITCH],np.maximum(0.,room-offset))
        return correct.apply(q,ref,action,t.stride,np.maximum(-step,lower/stride),
                             np.minimum(step,upper/stride))

    def confirm(issued):
        ack(issued)
        if t.active is not None:
            correct.acknowledge(issued)
    t.choose,t.acknowledge = adjust,confirm


def summarize(result):
    """Only the evaluator compares different roles or reads contact times."""
    rows = [r for case in result["cases"].values() for r in case["rows"]]
    early = [r for case in result["cases"].values() for r in case["rows"][:2]]
    for k,score in result["summary"].items():
        score["changes"] = {base:changes(rows,base,k)["repeat_return"]
                            for base in ("prior","frozen","fresh","broken") if base in rows[0]}
        score["early_repeats"] = sum(bool(r[k]["settled"]) and len(assisted(r[k]))>=2 for r in early)
        diff = Counter()
        for row in rows:
            frozen = row["frozen"]
            first = divergence(row[k],frozen)
            if first is None:
                diff["same"] += 1
            elif not frozen["hits"]:
                diff["missing"] += 1
            else:
                diff["before" if first<frozen["hits"][0]["ms"] else "after"] += 1
        score["first_vs_frozen"] = dict(diff)
    return result


def experiment(study,first,count,*,transfer=False,slow=False,fps=None,background=None,initial=None):
    profiles = {**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES}
    if slow:
        profiles = {k:profiles[k] for k in ("wrist","weak" if transfer else "partial")}
    if fps:
        profiles = {k:b for k,b in profiles.items() if b.fps==fps}
    roles = dict(prior="pan",relative="pan",frozen="pan_frozen")
    modes = dict(relative="learned")
    if study=="contrast":
        modes = dict(relative="up",down="down",strike="strike",away="away",opening="opening",later="later")
        roles.update(dict.fromkeys(modes,"pan"))
    elif study=="credit":
        modes = dict(relative="moved",still="still",aligned="aligned",active="active",rest="rest",accel="accel")
        roles.update(dict.fromkeys(modes,"pan"))
    elif study=="pilot":
        modes.update(lift="lift",fixed="fixed",slow="slow",fast="fast")
        roles.update(dict.fromkeys(("lift","fixed","slow","fast"),"pan"))
    elif study in ("check","short","carry"):
        roles.update(up="pan",strike="pan",broken="pan",fresh="pan")
        if study=="check":
            roles.update(cold="pan_cold",hold="hold",reset="reset")
        modes = dict(relative="later",up="up",strike="strike",broken="later",fresh="later")
        if study=="carry":
            roles = dict(prior="pan",relative="pan",up="pan",frozen="pan_frozen")
    elif study in ("validate","render","repeat"):
        # Reverse profile order to change what enters each new drive.
        if study!="repeat":
            profiles = dict(reversed(list(profiles.items())))
        roles.update(broken="pan")
        if study=="validate":
            roles.update(fresh="pan",cold="pan_cold",hold="hold",reset="reset")
        modes = dict(relative="up",broken="up",fresh="up")
    else:
        raise ValueError("Unknown study")

    def configure(t,k):
        if k not in modes:
            return
        if study=="credit":
            t.drop.learner.eligibility = partial(eligible,modes[k])
        elif study=="pilot":
            install(t,modes[k])
        elif modes[k]=="up" and t.lift_range is not None:
            t.compare_lift()
        elif t.lift_range is not None:
            Contrast(t.drop.learner,modes[k])

    def save(t,k,r):
        if hasattr(t,"clearance"):
            r["estimate"] = t.clearance.amount().tolist()
    placement = None
    if fps:
        placement = partial(place,offsets={},heights=dict.fromkeys(roles,.23 if fps==20 else .20),spread=.0325)
    result = evaluate(first,count,transfer=transfer,background=background,roles=roles,
                      profiles=profiles,wrist_blur=True,numeric=fps is None,placement=placement,
                      outcome=save,adjust=configure,initial=initial,clocks=dict.fromkeys(roles,ExposureClock),
                      trackers=dict.fromkeys(roles,PersistentStreak))
    result.update(study=study,slow=slow,fps=fps,room=background is not None,
                  initial=initial.updates if initial is not None else 0)
    for k,score in result["summary"].items():
        timing = Counter()
        for profile,case in result["cases"].items():
            for row in case["rows"]:
                r = row[k]
                timing[initial_timing(r,profiles[profile]) if r["acquired"] else "no_blade"] += 1
        score["timing"] = dict(timing)
    return summarize(result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",choices=("pilot","check","credit","contrast","short","carry","validate","render","repeat"))
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,required=True)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--slow",action="store_true")
    cli.add_argument("--fps",type=int,choices=(20,30))
    cli.add_argument("--background",type=Path)
    cli.add_argument("--memory",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1 or (a.background and not a.fps) or (a.slow and a.fps):
        cli.error("Expected positive count and either numeric or rendered inputs")
    image = None
    if a.background:
        image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    initial = None
    if a.memory:
        initial = read(a.memory,a.memory.parent.name)
        if initial is None:
            cli.error("Missing initial memory")
    result = experiment(a.study,a.first,a.count,transfer=a.transfer,slow=a.slow,
                        background=image,fps=a.fps,initial=initial)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
