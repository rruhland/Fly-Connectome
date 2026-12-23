"""Desk 08. Held pose deflection and asymmetric lift travel. Fake bus only."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_equilibrium import Equilibrium
from scripts.continual.bounce_pitch import response, strength
from .desk_score import start
from .load_score import LOADS, CHANGED, Loaded, LoadDrive, changes, recovery, score
from .pitch_score import PROFILES, TRANSFER, Grip
from .plate_score import CL694, HOME, Drive, World, build, run

ROLES = dict(hold="hold",reset="reset",ready="pan",relative="pan",reverse="pan",
             fresh="pan",frozen="pan_frozen",cold="pan_cold")
TRIM = dict(ROLES,trim="pan",translate="pan")
TRIM_ONLY = {k:v for k,v in ROLES.items() if k!="reverse"}
# Rounded stationary deflections observed across four earlier physical logs,
# measured in degrees from commanded home. No image or device profile needed.
OFFSETS = np.array([[-.18,.35,.70,.26,-.35],[-.18,.79,1.32,.79,-.26],
                    [.18,.79,.62,.70,.18],[-.26,1.23,.70,.26,-.26]])


class Opposite(Equilibrium):
    def relative(self,measured):
        return measured+self.offset


def mount(body,offset,transfer):
    """Drive tracks commands with an equilibrium offset, including on return."""
    base = LoadDrive if isinstance(body,Loaded) else Drive

    class Deflected(base):
        def __init__(self,home,body):
            super().__init__(home+offset,body)

        def issue(self,t,target):
            super().issue(t,np.asarray(target[:5])+offset)

    def world(arm,home,rng):
        return (Grip if transfer else World)(arm,home+offset,rng)

    return dict(drive_factory=Deflected,world_factory=world)


def situation(seed,transfer,mode):
    rng = np.random.default_rng(300000+seed)
    offset = OFFSETS[seed%len(OFFSETS)]
    counts = 11 if seed%4>=2 else 223
    if transfer:
        # Unseen load, mounting and clearance. Draw independently of the flight.
        offset = np.clip(offset*rng.uniform(.4,1.2,5)+rng.normal(0.,.12,5),-1.33,1.33)
        counts = int(rng.choice([7,16,38,90]))
    if mode=="level":
        offset = np.zeros(5)
    if mode=="free":
        counts = 223
    return np.deg2rad(offset),counts


def panel(first,count,*,transfer=False,mode="loaded",initial=None,roles=None,trim=False,
          trim_only=False,camera_factories=None,stroke=None,profiles=None,record=None,acquire=None,
          history=None,fixture=None):
    if roles is None:
        roles = TRIM_ONLY if trim_only else TRIM if trim else ROLES
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    memory = {k:initial for k,role in roles.items() if role=="pan" and k!="fresh"}
    weights = dict.fromkeys(roles,0.)
    if profiles is None:
        profiles = {**CHANGED,**TRANSFER} if transfer else {**LOADS,**PROFILES}
    cases,all_rows,switch,tight = {},[],[],[]
    for i,(name,body) in enumerate(profiles.items()):
        begin = first+i*count
        rows = []
        for seed in range(begin,begin+count):
            if history is not None:
                # Fork completed experience before any role sees this draw.
                history(memory,weights)
            offset,counts = situation(seed,transfer,mode)
            plant = mount(body,offset,transfer)
            row = {}
            for k,role in roles.items():
                if fixture is not None:
                    plant["fixture"] = fixture(k,begin,seed-begin,body,counts)
                def configure(t):
                    if acquire is not None:
                        acquire(t,k)
                    if k in ("reset","hold"):
                        return
                    t.pitch_weight = weights[k]
                    t.use_follow_through()
                    if k!="ready":
                        cls = Opposite if k=="reverse" else Equilibrium
                        t.equilibrium = cls(translate=not trim_only and k!="trim",
                                             trim=trim_only or (trim and k!="translate"))
                    if stroke is not None:
                        stroke(t,k)
                if camera_factories is not None:
                    plant["camera_factory"] = (camera_factories(k,weights[k])
                                               if callable(camera_factories) else camera_factories[k])
                r,t = run(model,arm,seed,body,role,configure=configure,memory=memory.get(k),
                          start_factory=partial(start,lift_counts=(counts,160,160)),
                          after=recovery(seed,body.noise),**plant)
                r["weight"] = t.pitch_weight
                if record is not None:
                    record(t,k,r)
                if t.equilibrium is not None:
                    r["error_deg"] = np.degrees(abs(t.equilibrium.offset-offset)).round(4).tolist()
                travel = response(t.session.log,t.active)
                if travel is not None:
                    weights[k] = strength(travel)
                if k in memory:
                    memory[k] = t.drop.learner.export()
                row[k] = r
            rows.append(row)
            if counts<20:
                tight.append(row)
        all_rows.extend(rows)
        if i:
            switch.extend(rows[:2])
        cases[name] = dict(first=begin,summary=score(rows),rows=rows)
        print(name,[(k,m["assisted_band"],m["repeat_return"],m["returned"])
                    for k,m in cases[name]["summary"].items() if k in ("ready","relative")],flush=True)
    return dict(first=first,count=count,mode=mode,transfer=transfer,trim=trim,trim_only=trim_only,
                summary=score(all_rows),
                switch=score(switch),tight=score(tight) if tight else {},n_tight=len(tight),
                paired={k:changes(all_rows,k,"relative") for k in roles if k!="relative"},
                cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=96400)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--mode",choices=("loaded","free","level"),default="loaded")
    parser.add_argument("--transfer",action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--trim",action="store_true",help="Also adapt downward travel to held offset")
    variants.add_argument("--trim-only",action="store_true",help="Adapt only the backswing")
    parser.add_argument("--out",type=Path,default=Path("runs/desk/equilibrium.json"))
    args = parser.parse_args()
    if args.count<=0:
        parser.error("count must be positive")
    data = panel(args.first,args.count,transfer=args.transfer,mode=args.mode,
                 trim=args.trim,trim_only=args.trim_only)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
