"""Desk 20. Compare short post-release camera gaps using only public observations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_exposure import ExposureClock
from scripts.continual.bounce_relay import Relay
from .arrival_score import delay, jittered
from .camera_timing import replay, timestamps
from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER
from .exposure_score import evaluate
from .guide_score import place
from .ready_views import PersistentStreak
from .travel_score import initial_timing


def initialize_world(camera,setup):
    """Run setup inside the guide placement, retaining all outer camera layers."""
    capture = camera.capture
    pending = True
    def start(t,world):
        nonlocal pending
        if pending:
            if t!=0.:
                raise ValueError("Expected world setup on the initial frame")
            setup(world)
            pending = False
            # Only unwrap ourselves if no renderer has wrapped us since.
            if camera.capture is start:
                camera.capture = capture
        return capture(t,world)
    camera.capture = start


def independent(t):
    """Offline alternative that reads wrist updates between table frames."""
    take = t.frames.take
    def events(data,sampled):
        yield from take(data,sampled)
        if t.active is None:
            return
        row = next((r for r in reversed(data["arm"]) if r["stamp"]<=sampled
                    and r.get("processed",0.)<=sampled),None)
        if row is not None and (row["mode"],row["fast"])==t.views.key:
            t.relay.refresh(t.frames.track,t.center,sampled,t.samples[-1]["stamp"],
                            t.marks[-1][0],row["stamp"],row["ball"])
    t.frames.take = events


def instrument(camera,stress):
    """Record truth on the evaluator side. Optionally vary wrist optics."""
    rng = np.random.default_rng(700000+int(camera.times[0]*1.e9))
    scale,radius = rng.uniform(.72,1.32),rng.uniform(21.,35.)
    bump = rng.uniform(-50.,50.,2)
    change = rng.uniform(.58,1.1)
    capture = camera.capture
    heights = {}
    def sample(t,w):
        due = camera.times[1]<=t
        capture(t,w)
        if w.ball[2]>1.:
            return
        heights[t] = float(w.ball[2]-.026)
        if not stress or not due or not camera.rows["arm"]:
            return
        row = camera.rows["arm"][-1]
        x,y,z,lost,glare = rng.random(5)
        if row["ball"] is None:
            return
        u,v,a = row["ball"]
        # Stress motion-dependent dropout, mount scale, a mid-flight
        # view shift and a small fraction of unrelated orange patches.
        u,v = u+(x-.5)*7,190+scale*(v-190)+(y-.5)*7
        if t>=change:
            u,v = np.array([u,v])+bump
        a = a*radius/27*(.88+.24*z)
        if lost<min(.70,.04+.31*abs(w.v[2])) or not (a<u<640-a and a<v<480-a):
            row["ball"] = None
        elif glare<.035:
            row["ball"] = [480.,320.,16.]
        else:
            row["ball"] = [u,v,a]
    camera.capture = sample
    return heights


def experiment(first,count,folder,*,study="pilot",transfer=False,fps=None,background=None,
               reverse=False,initial=None,method="fit",stress=False,comparison=None):
    profiles = {**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES}
    if fps:
        profiles = {k:b for k,b in profiles.items() if b.fps==fps}
    if reverse:
        profiles = dict(reversed(list(profiles.items())))
    if comparison is not None and hasattr(comparison,"profiles"):
        profiles = comparison.profiles(profiles)
    roles = dict(prior="pan",relative="pan")
    if comparison is not None:
        roles = comparison.roles
    elif study=="pilot":
        roles.update(flat="pan",size="pan",short="pan")
    elif study=="latest":
        roles.update(fixed="pan",still="pan",fit="pan")
    elif study=="check":
        roles.update(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold",
                     fresh="pan",broken="pan",flat="pan")
    elif study=="render":
        roles.update(frozen="pan_frozen",flat="pan")
    elif study!="pair":
        raise ValueError("Unknown relay experiment")
    if folder is None:
        clocks = {hz:jittered(hz,first+hz) for hz in (20,30)}
    else:
        clocks = {20:timestamps(folder/("observed.jsonl" if transfer else "fall.jsonl")),
                  30:timestamps(folder/"litmarks.jsonl")}

    heights = {}
    def placement(camera,k):
        camera.initial_tick = int(np.random.default_rng(int(camera.times[1]*1.e9)).integers(10))
        replay(camera,clocks[camera.body.fps],table_saving=.004)
        heights[k] = instrument(camera,stress)
        if comparison is not None and hasattr(comparison,"vary_world"):
            comparison.vary_world(camera,k)
        if fps:
            if comparison is not None and hasattr(comparison,"placement"):
                comparison.placement(camera,k)
            else:
                place(camera,k,offsets={},heights={k:.23 if fps==20 else .20},spread=.0325)

    def configure(t,k):
        if t.lift_range is not None and roles[k]=="pan":
            t.compare_lift()
        if comparison is not None:
            comparison.configure(t,k)

    def waiting(t,k):
        t.idle_interval = lambda now:delay("regular",now,t.frames.processing)
        if comparison is not None and hasattr(comparison,"waiting"):
            comparison.waiting(t,k)
        if k!="prior" or comparison is not None:
            mode = k if comparison is None and k in ("flat","size","short","fit","fixed","still") else method
            t.drop.clock = t.relay = Relay(mode)
            if t.relay.independent:
                independent(t)

    def outcome(t,k,r):
        clock = t.relay
        r["fills"] = len(clock.used) if clock else 0
        r["fits"] = clock.pairs if clock else 0
        r["errors_mm"] = [[round(1000*abs(z-heights[k][now]),2) for z in estimates]
                          for now,_,_,*estimates in (clock.used if clock else ()) if now in heights[k]]
        r["last_ms"] = r["targets"][-1][0] if r["targets"] else None
        if comparison is not None:
            comparison.outcome(t,k,r)

    result = evaluate(first,count,transfer=transfer,background=background,roles=roles,
                      profiles=profiles,wrist_blur=True,numeric=fps is None,placement=placement,
                      adjust=configure,waiting=waiting,initial=initial,clocks=dict.fromkeys(roles,ExposureClock),
                      outcome=outcome,trackers=dict.fromkeys(roles,PersistentStreak),
                      faces=getattr(comparison,"faces",None),history=getattr(comparison,"history",None),
                      fixture=getattr(comparison,"fixture",None))
    result.update(study=study,fps=fps,reverse=reverse,room=background is not None,
                  recorded=folder is not None,method=method,stress=stress)
    for k,score in result["summary"].items():
        timing = Counter()
        for profile,case in result["cases"].items():
            for row in case["rows"]:
                r = row[k]
                timing[initial_timing(r,profiles[profile]) if r["acquired"] else "no_blade"] += 1
        score["timing"] = dict(timing)
        rows = [row[k] for case in result["cases"].values() for row in case["rows"]]
        score["assisted_reads"] = sum(r["fills"] for r in rows)
        score["using_relay"] = sum(r["fills"]>0 for r in rows)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",choices=("pilot","pair","check","render","latest"))
    cli.add_argument("--first",type=int,default=121200)
    cli.add_argument("--count",type=int,default=6)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--stress",action="store_true")
    cli.add_argument("--method",default="fit",choices=("fit","short","size","latest","fixed"))
    cli.add_argument("--synthetic",action="store_true")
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
    result = experiment(a.first,a.count,None if a.synthetic else a.folder,study=a.study,transfer=a.transfer,
                        fps=a.fps,method=a.method,reverse=a.reverse,background=image,stress=a.stress)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
