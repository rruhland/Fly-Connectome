"""Desk 04. Can measured launch response transfer to the next drop? Offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_arc import arcs, damping, first_rise
from scripts.continual.bounce_balance import Level
from scripts.continual.bounce_pickup import Pickup
from .plate_score import BODIES, Body, CL694, HOME, RELEASE, build, compare, run, summarize

ROLES = ("hold","reset","desk","soft","adapt","frozen","cold","reverse","carry","desk_carry")
EXTRA = {
    "quick_dim":Body(20,.048,.012,(30,32,29,34,25),820,.14,.06,.09),
    "heavy_light":Body(30,.022,.059,(24,4,9,17,23),280,.56,.075,.04),
    "uneven":Body(30,.025,.024,(31,16,32,31,28),580,.25,.045,.05),
    "stalled":Body(20,.038,.075,(15,0,0,9,13),140,.87,.075,.17),
}


def configure(trial,blend,*,optical=False):
    """Vary home attitude assumption and pitch gain without adding movements."""
    if not blend:
        return
    p = trial.drop.player
    if not optical and blend>=.5:
        p.arm = Level(p.arm,trial.home)
    original = trial.choose

    def choose(q,reference):
        action = original(q,reference)
        action[1:4] *= 1.-(.65 if optical else .4)*blend
        return action

    trial.choose = choose


def audit(cases,role):
    """Offline one-to-one association. Neither delay nor hits enter the motor."""
    errors = []
    early = later = missing = unmatched = eligible = matched = 0
    for name,case in cases.items():
        delay = {**BODIES,**EXTRA}[name].delay
        for row in case["rows"]:
            entry = row[role]
            found = list(entry["arcs"])
            if entry["active"] is None:
                missing += 1
            elif entry["hits"] and entry["active"]>RELEASE+entry["hits"][0]["ms"]/1000:
                later += 1
            else:
                early += 1
            for h in entry["hits"]:
                stamp = RELEASE+delay+h["ms"]/1000
                eligible += int(h["rise"]>=45)
                nearest = min(found,key=lambda x:abs(x["stamp"]-stamp),default=None)
                if nearest is not None and abs(nearest["stamp"]-stamp)<=.040:
                    found.remove(nearest)
                    matched += int(h["rise"]>=45)
                    errors.append(abs(nearest["height"]*1000-h["rise"]))
            unmatched += len(found)
    return dict(matched=matched,eligible=eligible,unmatched=unmatched,
                below_threshold=len(errors)-matched,trigger_by_first=early,
                late=later,missing=missing,
                mae_mm=round(float(np.mean(errors)),2) if errors else None,
                p95_mm=round(float(np.percentile(errors,95)),2) if errors else None)


def study(start,count,*,report=print,optical=False,reverse_order=False):
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    state = {k:Pickup() for k in ROLES}
    attenuate = {k:0. for k in ROLES}
    carry = {"carry":None,"desk_carry":None}
    results,rows = {},[]
    bodies = list({**BODIES,**EXTRA}.items())
    if reverse_order:
        bodies.reverse()
    for index,(name,body) in enumerate(bodies):
        first = start+index*count
        block = []
        for seed in range(first,first+count):
            row = {}
            for k in ROLES:
                role = {"hold":"hold","reset":"reset","cold":"pan_cold","frozen":"pan_frozen"}.get(k,"pan")
                blend = attenuate[k] if optical else state[k].blend()
                if k=="reverse":
                    blend = 1.-blend
                if k in ("hold","reset","desk","desk_carry"):
                    blend = 0.
                if k=="soft":
                    blend = 1.
                entry,trial = run(model,arm,seed,body,role,
                    configure=lambda t:configure(t,blend,optical=optical),memory=carry.get(k))
                if k in carry:
                    carry[k] = trial.drop.learner.export()
                state[k] = state[k].learn(trial.session.log,trial.active)
                entry.update(blend=blend,strength=state[k].strength,samples=state[k].samples)
                if optical:
                    inputs = trial.samples,trial.center,trial.active
                    rise = first_rise(*inputs)
                    attenuate[k] = damping(attenuate[k],rise)
                    entry.update(rise=rise,arcs=[vars(x) for x in arcs(*inputs)],active=trial.active)
                row[k] = entry
            block.append(row)
        rows.extend(block)
        scores = summarize(block)
        results[name] = dict(first=first,summary=scores,rows=block)
        report(name,[(k,scores[k]["band"],scores[k]["repeat"]) for k in ("desk","soft","adapt","carry")],
               [round(r["adapt"]["blend"],1) for r in block],flush=True)
    changes = {a+" vs "+b:compare(rows,a,b) for a,b in
               [("adapt",b) for b in ("desk","soft","frozen","cold","reverse","hold","reset")]+
               [("carry","adapt"),("carry","desk_carry")]}
    return dict(start=start,count=count,optical=optical,reverse_order=reverse_order,
                summary=summarize(rows),changes=changes,cases=results,
                audit={k:audit(results,k) for k in ROLES} if optical else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=94100)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--optical",action="store_true")
    parser.add_argument("--reverse-order",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.count<1:
        parser.error("count must be positive")
    if args.out is None:
        args.out = Path("runs/desk")/("optical.json" if args.optical else "pickup.json")
    data = study(args.start,args.count,optical=args.optical,reverse_order=args.reverse_order)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    print(data["changes"])


if __name__=="__main__":
    main()
