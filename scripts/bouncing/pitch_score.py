"""Desk 06. Does early joint travel predict when to flatten a stroke? Offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_pitch import response, strength
from .pickup_score import EXTRA
from .plate_score import BODIES, Body, CL694, HOME, World, build, compare, run, summarize

ROLES = dict(hold="hold",reset="reset",desk="pan",fixed="pan",adapt="pan",
             fresh="pan",frozen="pan_frozen",cold="pan_cold")
PROFILES = {**BODIES,**EXTRA}
TRANSFER = {
    "fast_skew":Body(30,.037,.013,(28,28,35,33,29),730,.17,.07,.085),
    "shoulder":Body(30,.021,.037,(28,0,21,32,23),485,.41,.08,.055),
    "dim_lag":Body(20,.058,.055,(29,12,25,26,25),380,.53,.10,.13),
    "wrist":Body(30,.023,.083,(22,0,0,12,21),185,.67,.055,.05),
    "fast_dark":Body(20,.039,.014,(32,31,33,30,31),705,.12,.06,.11),
    "backlash":Body(30,.021,.022,(34,21,34,30,31),645,.69,.065,.04),
    "dim_load":Body(20,.049,.031,(25,11,12,21,12),410,.43,.07,.10),
    "fast_load":Body(30,.022,.012,(32,26,28,24,25),660,.28,.04,.025),
}


class Grip(World):
    """Test sensitivity to a changed mount, leverage and imperfect pitch axes."""
    def __init__(self,arm,q,rng):
        self.ratios = rng.uniform(.78,1.22,3)
        super().__init__(arm,q,rng)
        self.jac *= rng.uniform(.83,1.17,(1,5))
        self.mount *= 1.8
        self.blade,self.normal = self.pose(q)

    def pose(self,q):
        effective = q.copy()
        effective[1:4] = self.home[1:4]+self.ratios*(q[1:4]-self.home[1:4])
        _,normal = super().pose(effective)
        return self.jac@(q-self.home),normal


def assisted(row):
    return [e for e in row["hits"] if e["active"] and e["speed"]>.01 and e["rise"]>=45]


def report(rows):
    summary = summarize(rows)
    for role,result in summary.items():
        groups = [assisted(row[role]) for row in rows]
        result["assisted_band"] = sum(120<=e["rise"]<=200 for g in groups for e in g)
        result["triple"] = sum(len(g)>=3 for g in groups)
    return summary


def paired(rows,prior,role="adapt"):
    delta = [int(len(assisted(r[role]))>=2)-int(len(assisted(r[prior]))>=2) for r in rows]
    return dict(band=compare(rows,role,prior),
                repeated=dict(gained=delta.count(1),lost=delta.count(-1)))


def panel(start,count,reverse=False,*,initial=None,roles=ROLES,transfer=False):
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    memory = dict.fromkeys(("desk","adapt","fixed"),initial)
    weight = dict.fromkeys(roles,0.)
    cases,all_rows,switch = {},[],[]
    profiles = list((TRANSFER if transfer else PROFILES).items())
    if reverse:
        profiles.reverse()
    for i,(name,body) in enumerate(profiles):
        first = start+i*count
        rows = []
        for seed in range(first,first+count):
            row = {}
            for k,role in roles.items():
                def configure(t):
                    if k=="fixed":
                        t.pitch_weight = 1.
                    elif k not in ("desk","reset","hold"):
                        t.pitch_weight = weight[k]
                r,trial = run(model,arm,seed,body,role,configure=configure,memory=memory.get(k),
                              world_factory=Grip if transfer else World)
                r["weight"] = trial.pitch_weight
                r["travel"] = response(trial.session.log,trial.active)
                if r["travel"] is not None:
                    weight[k] = strength(r["travel"])
                if k in memory:
                    memory[k] = trial.drop.learner.export()
                row[k] = r
            rows.append(row)
        cases[name] = dict(first=first,summary=report(rows),rows=rows)
        all_rows.extend(rows)
        if i:
            switch.extend(rows[:2])
        print(name,[(k,s["band"],s["repeat"]) for k,s in cases[name]["summary"].items()],flush=True)
    return dict(start=start,count=count,reverse=reverse,transfer=transfer,summary=report(all_rows),
                switch=report(switch),paired={k:paired(all_rows,k) for k in roles if k!="adapt"},
                cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=95400)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--out",type=Path,default=Path("runs/desk/pitch.json"))
    args = parser.parse_args()
    if args.count<=0:
        parser.error("count must be positive")
    report = panel(args.start,args.count,args.reverse,transfer=args.transfer)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
