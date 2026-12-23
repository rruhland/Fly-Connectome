"""Desk 10. Initial motor reference and timing. Offline, fake bus only."""
import argparse
from functools import partial
import json
from pathlib import Path

from scripts.continual.bounce_stroke import lead
from .equilibrium_score import CHANGED, LOADS, TRANSFER, panel
from .latency_score import BUDGETS, Delivered, ROLES

DEV = dict(prior="pan",origin="pan",timed="pan",fixed="pan",relative="pan")
CHECK = dict(ROLES,adaptive="pan")
SLOW = dict(prior="pan",relative="pan",adaptive="pan",latest="pan",frozen="pan")


def configure(trial,key,*,method):
    if key=="prior":
        return
    variant = method if key in ("fresh","cold","frozen","relative","latest") else key
    ticks = 0. if variant=="origin" else 3. if variant=="fixed" else lead(trial.pitch_weight)
    trial.start_stroke(origin=variant!="timed",advance=ticks)


def evaluate(first,count,*,method="origin",transfer=False,initial=None,roles=CHECK,read_ms=11,
             slow=False):
    # Model the previous snapshot before encoder readback as an extra
    # visibility delay, leaving the original camera timestamps intact.
    budget = tuple(t+read_ms for t in BUDGETS["native"])
    cameras = dict.fromkeys(roles,partial(Delivered,budget=budget))
    profiles = None
    if slow:
        profiles = (dict(wrist=TRANSFER["wrist"],weak=CHANGED["weak"]) if transfer else
                    dict(wrist=LOADS["wrist"],partial=LOADS["partial"]))
        cameras["latest"] = partial(Delivered,budget=BUDGETS["native"])
    data = panel(first,count,transfer=transfer,initial=initial,roles=roles,trim_only=True,
                 camera_factories=cameras,stroke=partial(configure,method=method),profiles=profiles)
    data.update(method=method,read_ms=read_ms,slow=slow)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=97800)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--read-ms",type=int,default=11)
    parser.add_argument("--transfer",action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dev",action="store_true")
    group.add_argument("--slow",action="store_true")
    parser.add_argument("--method",choices=("origin","fixed","adaptive"),default="origin")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.count<=0 or args.read_ms<0:
        parser.error("Expected positive count and nonnegative delay")
    result = evaluate(args.first,args.count,transfer=args.transfer,method=args.method,
                      roles=DEV if args.dev else SLOW if args.slow else CHECK,
                      read_ms=args.read_ms,slow=args.slow)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
