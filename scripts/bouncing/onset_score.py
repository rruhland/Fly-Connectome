"""Desk 13. Offline acquisition and strike tests with the Sandbox fake bus."""
import argparse
from functools import partial
import json
from pathlib import Path

from scripts.continual.bounce_onset import Pause
from .equilibrium_score import CHANGED, LOADS, TRANSFER, panel
from .residual_score import camera, prepare, record
from .travel_score import timing_counts
from .stroke_score import Snapshot, BUDGETS

DEV = dict(prior="pan",relative="pan",table="pan",aligned="pan",latest="pan")
CHECK = dict(prior="pan",relative="pan",broken="pan",fresh="pan",frozen="pan_frozen",
             cold="pan_cold",reset="reset",hold="hold")
WINDOW = dict(prior="pan",relative="pan",bridge="pan",opening="pan",native="pan",refresh="pan")
CONFIRM = dict(CHECK,clock="pan",bridge="pan")


def evaluate(first,count,*,transfer=False,slow=False,initial=None,roles=DEV,study="paired"):
    profiles = None
    if slow:
        profiles = (dict(wrist=TRANSFER["wrist"],weak=CHANGED["weak"]) if transfer else
                    dict(wrist=LOADS["wrist"],partial=LOADS["partial"]))

    def configure(t,k):
        prepare(t,k if k in ("frozen","broken","cold") else "relative",
                timing=True,recheck=True,conditional=True)

    def acquire(t,k):
        if study=="confirm":
            if k not in ("prior","clock"):
                t.frames.use_pause()
                t.frames.track.bridge = k=="bridge"
            return
        if study=="window":
            if k not in ("prior","refresh"):
                t.frames.track = Pause(t.frames.track.blade,firm=True,bridge=k=="bridge")
                t.frames.latest_wrist = True
            if k in ("opening","refresh"):
                original = t.cycle
                def cycle(data,deadline):
                    if t.active is not None and t.pitch_weight:
                        data = data(deadline-.050-.011)
                    return original(data,deadline)
                t.cycle = cycle
            return
        if k not in ("prior","latest"):
            t.frames.track = Pause(t.frames.track.blade,paired=k!="table")
        t.frames.latest_wrist = k not in ("prior","aligned","table")

    def save(t,k,r):
        record(t,k,r)
        r["cue"] = getattr(t.frames.track,"cue",None)
        r["at"] = round(1000*(t.active-.5)) if t.active is not None else None

    def cameras(k,weight):
        if study=="confirm" and k!="prior":
            return partial(Snapshot,budget=BUDGETS["native"])
        if study=="window" and k in ("opening","native","refresh"):
            return partial(Snapshot,budget=BUDGETS["native"])
        return camera(k,weight)

    data = panel(first,count,transfer=transfer,roles=roles,initial=initial,trim_only=True,
                 camera_factories=cameras,stroke=configure,record=save,profiles=profiles,acquire=acquire)
    data["initial"] = timing_counts(data)
    data["slow"] = slow
    data["study"] = study
    return data


def main():
    from . import onset_controls as checks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("paired","window","confirm","stress","pixels","archive"))
    parser.add_argument("--first",type=int,required=False)
    parser.add_argument("--count",type=int)
    parser.add_argument("--slow",action="store_true")
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--background",type=Path,help="Optional local two-view RGB array")
    parser.add_argument("--folder",type=Path,default=Path("runs/ready"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.study!="archive" and (args.first is None or not args.count or args.count<1):
        parser.error("Supply --first and a positive --count")
    if args.study=="archive":
        data = checks.archived(args.folder)
    elif args.study=="stress":
        data = {name:checks.stress(args.first,args.count,name) for name in checks.CASES}
    elif args.study=="pixels":
        import numpy as np
        bg = None
        if args.background:
            bg = np.ascontiguousarray(np.load(args.background,allow_pickle=False)[0,:,:,::-1])
        data = {name:checks.appearance(args.first,args.count,name,bg)
                for name in ("fast","auto","dim","change")}
    else:
        roles = {"paired":DEV,"window":WINDOW,"confirm":CONFIRM}[args.study]
        data = evaluate(args.first,args.count,slow=args.slow,transfer=args.transfer,
                        roles=roles,study=args.study)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
