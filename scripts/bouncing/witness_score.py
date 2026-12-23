"""Desk 18. Independent observations before the first command. Offline only."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_exposure import ExposureClock
from scripts.continual.bounce_phase import interval
from scripts.continual.bounce_witness import Witness
from .camera_timing import replay, timestamps
from .desk import DeskFrames
from .exposure_score import evaluate
from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER
from .guide_score import place
from .onset_controls import CASES, controls
from .ready_views import PersistentStreak
from .travel_score import initial_timing

MODES = ("firm","pair","fast","lead")
PHASE = ("sync","short","long","late","poll")
BUDGET = ("delivery","vision","motor","both","sync")
LOOKUP = ("lookup","aligned","frozen","cold","reset","hold")


def wrist(data,through,key):
    r = next((r for r in reversed(data["arm"]) if r["stamp"]<=through and
              r.get("processed",0.)<=through),None)
    if r and through-r["stamp"]<=.07 and (r["mode"],r["fast"])==key:
        return r
    return None


def detect(data,ref,begin,end,*,modes=MODES):
    views = {}
    for k in ("prior",*modes):
        v = views[k] = DeskFrames(ref,begin-.2)
        v.use_pause()
        if k!="prior":
            v.track = Witness(ref,mode=k)
    result = dict.fromkeys(views)
    keys = {}
    for now in np.arange(begin,end,1/30):
        rows = {k:[r for r in data[k] if r["stamp"]+cost<=now]
                for k,cost in (("table",.009),("arm",.001))}
        for k,v in views.items():
            if result[k] is not None:
                continue
            for t,key,blade,_,pair in v.take(rows,now):
                keys[k] = key
                v.track.observe(t,*pair,blade)
            if k!="prior" and v.track.partial is not None:
                r = wrist(rows,now,keys[k])
                if r is not None:
                    v.track.confirm(r["stamp"],r["ball"])
            if v.track.released:
                result[k] = now
        if all(t is not None for t in result.values()):
            break
    return result


def stress(first,count,case):
    rows = [detect(controls(i,case),[405,375,82],0.,1.95) for i in range(first,first+count)]
    for k in rows[0]:
        times = [round(1000*(r[k]-1.)) for r in rows if r[k] is not None]
        print(case,k,len(times),sum(t<0 for t in times),
              round(np.mean(times),1) if times else None,
              sum(r[k] is not None and (r["prior"] is None or r[k]<r["prior"]) for r in rows),flush=True)


def archive(folder):
    for name,indices in {"observed":[737,1136],"fall":[807,868,988,1006,1067],"litmarks":[3078,3134]}.items():
        rows = [json.loads(line) for line in (folder/f"{name}.jsonl").read_text().splitlines()]
        table = [r[1:] for r in rows if r[0]=="table"]
        for i in indices:
            ref = np.r_[np.median([r[1] for r in table[i-5:i] if r[1] is not None],axis=0),90.]
            data = dict(table=[],arm=[])
            for key,t,blade,ball,*_ in rows:
                dt = t-table[i][0]
                if -.5<=dt<=.175:
                    data[key].append(dict(stamp=1.+dt,blade=blade,ball=ball,mode="auto",fast=name=="litmarks"))
            trials = [detect(data,ref,.55+phase,1.18) for phase in np.arange(8)/240]
            print(name,i,{k:[round(1000*(r[k]-1)) for r in trials if r[k] is not None] for k in trials[0]})


def install(t,mode):
    track = t.frames.track = Witness(t.frames.track.blade,mode=mode)
    take = t.frames.take
    def events(data,through):
        yield from take(data,through)
        if t.active is not None or t.drop.reads<2 or not track.partial:
            return
        r = wrist(data,through,t.views.key)
        if r is None:
            return
        cue = track.confirm(r["stamp"],r["ball"])
        if cue is not None:
            when,height = cue
            t.active = through
            # Unfreeze the measured table height at its original timestamp.
            # The confirming wrist sighting never supplies a height estimate.
            for stamp,point in t.drop.clock.samples:
                if stamp==when:
                    point[2] = t.center[2]+height
    t.frames.take = events


def cadence(t,mode):
    take = t.frames.take
    def events(data,through):
        # Only the completed native processing budget is available.
        rows = [r if "processed" in r else dict(r,processed=r["stamp"]+.009,native=True)
                for r in data["table"]]
        yield from take(dict(data,table=rows),through)
    t.frames.take = events
    def wait(now):
        if mode=="poll":
            return .025
        return interval(now,t.frames.processing,
                        dict(sync=.006,short=.003,long=.010,late=.018)[mode])
    t.idle_interval = wait


def experiment(first,count,*,transfer=False,fps=None,background=None,modes=MODES,
               folder=None,initial=None):
    profiles = {**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES}
    if fps:
        profiles = {k:b for k,b in profiles.items() if b.fps==fps}
    roles = dict.fromkeys(("prior",*modes),"pan")
    roles["relative"] = roles.pop(modes[0])
    if modes[0]=="lookup":
        for k,role in dict(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold").items():
            if k in roles:
                roles[k] = role
    if any(k in modes for k in ("lookup","delivery","motor","both","vision")) and not folder:
        raise ValueError("Need recorded clocks for the latency experiments")
    clocks = {}
    if folder:
        clocks = {20:timestamps(folder/("observed.jsonl" if transfer else "fall.jsonl")),
                  30:timestamps(folder/"litmarks.jsonl")}
    def placement(camera,k):
        mode = modes[0] if k=="relative" else k
        if clocks:
            saved = min(.020,camera.body.delay) if mode in ("delivery","both") else 0.
            if mode in ("motor","both"):
                camera.drive_saving = min(.020,camera.body.lag)
            replay(camera,clocks[camera.body.fps],delivery_saving=saved,faster_table=mode=="vision",
                   table_saving=.004 if modes[0]=="lookup" and k!="prior" else 0.)
        if fps:
            place(camera,k,offsets={},heights={k:.23 if fps==20 else .20},spread=.0325)
    def configure(t,k):
        if t.lift_range is not None and roles[k]=="pan":
            t.compare_lift()
        if k!="prior":
            mode = modes[0] if k=="relative" else k
            if mode=="aligned":
                cadence(t,"sync")
            elif mode in PHASE:
                cadence(t,mode)
            elif mode in MODES:
                install(t,mode)
    result = evaluate(first,count,transfer=transfer,background=background,roles=roles,
                      profiles=profiles,wrist_blur=True,numeric=fps is None,placement=placement,
                      adjust=configure,initial=initial,clocks=dict.fromkeys(roles,ExposureClock),
                      trackers=dict.fromkeys(roles,PersistentStreak))
    result.update(modes=modes,fps=fps,recorded=folder is not None,room=background is not None)
    for k,score in result["summary"].items():
        timing = Counter()
        for profile,case in result["cases"].items():
            body = profiles[profile]
            if (modes[0] if k=="relative" else k) in ("motor","both"):
                body = replace(body,lag=max(0.,body.lag-.020))
            for row in case["rows"]:
                r = row[k]
                timing[initial_timing(r,body) if r["acquired"] else "no_blade"] += 1
        score["timing"] = dict(timing)
        latency = [row[k]["at"] for case in result["cases"].values() for row in case["rows"]
                   if row[k]["at"] is not None]
        score["mean_ms"] = float(np.mean(latency)) if latency else None
    return result


def main():
    studies = dict(witness=MODES,phase=PHASE,trace=("sync","long","late","poll"),
                   budget=BUDGET,lookup=LOOKUP)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",choices=(*studies,"archive","stress"))
    cli.add_argument("--first",type=int,default=116000)
    cli.add_argument("--count",type=int,default=5)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--fps",type=int,choices=(20,30))
    cli.add_argument("--background",type=Path)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--out",type=Path)
    a = cli.parse_args()
    if a.count<1 or (a.background and not a.fps):
        cli.error("Expected a positive count and --fps with a background")
    if a.study=="archive":
        return archive(a.folder)
    if a.study=="stress":
        for case in CASES:
            stress(a.first,a.count,case)
        return
    if not a.out:
        cli.error("Specify --out for a simulation")
    modes = studies[a.study]
    if a.study=="lookup" and a.fps:
        modes = modes[:3]
    image = None
    if a.background:
        image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    folder = a.folder if a.study in ("trace","budget","lookup") else None
    result = experiment(a.first,a.count,transfer=a.transfer,fps=a.fps,background=image,
                        modes=modes,folder=folder)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
