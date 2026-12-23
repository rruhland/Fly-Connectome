"""Desk 19. Vary controller phase independently of delivery and simulated release."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_arrival import arrival
from scripts.continual.bounce_exposure import ExposureClock
from scripts.continual.bounce_phase import interval
from .camera_timing import replay, timestamps
from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER
from .exposure_score import evaluate
from .guide_score import place
from .ready_views import PersistentStreak
from .travel_score import initial_timing


def delay(mode,now,history):
    if mode=="paced":
        from scripts.continual.bounce_slot import slot
        return slot(now,history,method=mode) or 1/30
    if mode=="prior":
        return 1/30
    if mode=="sync":
        return interval(now,history)
    if mode=="poll":
        return .024
    return arrival(now,history,margin={"short":.003,"long":.010}.get(mode,.006),
                   regular=mode=="regular") or 1/30


def jittered(fps,seed):
    """Asynchronous exposures, without the local cameras' 16 ms quantization."""
    rng = np.random.default_rng(seed)
    def stream():
        times = np.arange(fps*90)/fps+rng.uniform(0.,1/fps)
        times += np.clip(rng.normal(0.,.003,len(times)),-.007,.007)
        return times[rng.random(len(times))>.035]
    return stream(),stream()


def experiment(first,count,folder,*,study="pilot",transfer=False,fps=None,background=None,
               reverse=False,initial=None):
    profiles = {**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES}
    if fps:
        profiles = {k:b for k,b in profiles.items() if b.fps==fps}
    if reverse:
        profiles = dict(reversed(list(profiles.items())))
    roles = dict(prior="pan",relative="pan")
    if study=="pilot":
        roles.update(sync="pan",poll="pan",short="pan",long="pan")
    elif study=="screen":
        roles.update(sync="pan",poll="pan")
    elif study in ("check","confirm"):
        roles.update(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold",
                     fresh="pan",broken="pan")
    elif study=="render":
        roles.update(frozen="pan_frozen")
    elif study=="regular":
        roles.update(unfiltered="pan",frozen="pan_frozen")
    else:
        raise ValueError("Unknown timing experiment")
    if folder is None:
        clocks = {hz:jittered(hz,first+hz) for hz in (20,30)}
    else:
        clocks = {20:timestamps(folder/("observed.jsonl" if transfer else "fall.jsonl")),
                  30:timestamps(folder/"litmarks.jsonl")}

    def placement(camera,k):
        # Matched first readback offset without changing the camera/plant draws.
        camera.initial_tick = int(np.random.default_rng(int(camera.times[1]*1.e9)).integers(10))
        replay(camera,clocks[camera.body.fps],table_saving=.004)
        if fps:
            place(camera,k,offsets={},heights={k:.23 if fps==20 else .20},spread=.0325)

    def configure(t,k):
        if t.lift_range is not None and roles[k]=="pan":
            t.compare_lift()

    def waiting(t,k):
        if k!="prior":
            mode = "regular" if study in ("regular","confirm") and k!="unfiltered" else k
            t.idle_interval = lambda now:delay(mode,now,t.frames.processing)

    result = evaluate(first,count,transfer=transfer,background=background,roles=roles,
                      profiles=profiles,wrist_blur=True,numeric=fps is None,placement=placement,
                      adjust=configure,waiting=waiting,initial=initial,clocks=dict.fromkeys(roles,ExposureClock),
                      trackers=dict.fromkeys(roles,PersistentStreak))
    result.update(study=study,fps=fps,reverse=reverse,room=background is not None,
                  recorded=folder is not None)
    for k,score in result["summary"].items():
        timing = Counter()
        for profile,case in result["cases"].items():
            for row in case["rows"]:
                r = row[k]
                timing[initial_timing(r,profiles[profile]) if r["acquired"] else "no_blade"] += 1
        score["timing"] = dict(timing)
        rows = [row[k] for case in result["cases"].values() for row in case["rows"]]
        for key in ("at","age_ms","idle_reads"):
            nums = [r[key] for r in rows if r[key] is not None]
            score["mean_"+key] = float(np.mean(nums)) if nums else None
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",choices=("pilot","screen","check","render","regular","confirm"))
    cli.add_argument("--first",type=int,default=118100)
    cli.add_argument("--count",type=int,default=6)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--synthetic",action="store_true",help="Use jittered clocks instead of local recordings")
    cli.add_argument("--fps",type=int,choices=(20,30))
    cli.add_argument("--background",type=Path)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1 or (a.background and not a.fps):
        cli.error("Expected a positive count and --fps with a background")
    image = None
    if a.background:
        image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    result = experiment(a.first,a.count,None if a.synthetic else a.folder,study=a.study,transfer=a.transfer,fps=a.fps,
                        reverse=a.reverse,background=image)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
