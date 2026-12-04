"""Learn the feedback that a physically displaced teacher actually issues while recovering."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt483_local_servo as parent
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt484_recovery_coaching")
PLAN=ROOT/"protocol.json"
TICKS=540
source,course=parent.source,parent.court


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p["pins"].items()):
            raise ValueError("Changed protocol or input")
        return p
    previous=parent.seal()
    alloc=_read(parent.ROOT/"allocation.json")
    assessed={c['id'] for c in previous["assessment"]}
    practice=[c for c in alloc["assessment"] if c["id"] not in assessed]
    p=source.direct.lesson.prior.seal(ROOT/"allocation.json",Path(__file__),4841204,5,484)
    cards=[c for width in ("compact","lateral") for c in [k for k in p["assessment"] if k["exposure"]==width][:6]]
    training={c["id"] for c in practice}
    if training & {c["id"] for c in cards}:raise ValueError("Practice overlaps evaluation")
    pins=[parent.PLAN,parent.ROOT/"carried.npz",Path(__file__),Path(parent.partner.__file__),source.PLAN]
    plan=dict(pins={str(f):_hash(f) for f in pins}, practice=practice, held=cards,
              shots={**alloc["shots"],**p["shots"]}, ticks=TICKS,
              method="Twinned experiential lessons on the same real starts. One teacher practices ordinarily. "
              "The other receives a bounded four-clock signed physical command disturbance per incoming observed ball. "
              "The paired lessons end together at their shorter length for fitting. Discard the forced windows from "
              "both fits. Each student gets the same number of ordinary teacher-issued examples in addition to the "
              "existing TT483 memory. Follow all students to natural end in the twelve independent test points on TT478.")
    _write(PLAN,plan)
    return plan


def collect(core):
    plan=seal()
    source.worker([core],"teacher")
    model=source.TEACHER
    arena,res=source.motor.WORLD[0]
    stride,lo,hi=res[2:]
    for card in plan["practice"]:
        for role in ("clean","disturbed"):
            dest=ROOT/f"lesson-{card['id']}-{role}.json.gz"
            if dest.exists():continue
            original=model.step
            rng=np.random.default_rng([4841204,card["id"]])
            forced=[]
            active=False
            inbound=0
            onset=0
            direction=np.zeros(6)
            def act(t,eye,x,q,ref,base):
                nonlocal active,inbound,onset,direction
                target=original(t,eye,x,q,ref,base)
                if x is not None and x[4]>.9:
                    active=False
                if x is not None and x[4]<-.9 and not active:
                    active=True
                    inbound=0
                    onset=int(rng.integers(5,15))
                    direction=np.r_[rng.normal(size=5),0.]
                    direction*=.48/max(abs(direction))
                if not active:return target
                inbound+=1
                if not onset<=inbound<onset+4:return target
                forced.append(t)
                if role=="clean":return target
                u=np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
                return ref+np.clip(u+direction,-.8,.8)*stride
            with (patch.object(arena,"max_steps",TICKS),patch.object(model,"step",act),
                  parent.partner.enabled([])):
                result=source.teacher_one(card,plan["shots"][str(card["id"])])
            tape=result["public_demonstration"]
            _write(dest,dict(card=card,role=role,plan=_hash(PLAN),scheduled=forced,
                             demo=tape,events=result["events"],placements=result["placements"]))
            print(card["id"],role,len(tape),len(forced),flush=True)


def fit():
    plan=seal()
    roles=("clean","disturbed")
    with np.load(parent.ROOT/"carried.npz") as old:
        books={role:{name:[old[name]] for name in old.files} for role in roles}
    ledger=[]
    for card in plan["practice"]:
        pair=[_read(ROOT/f"lesson-{card['id']}-{role}.json.gz") for role in roles]
        n=min(len(v["demo"]) for v in pair)
        dropped=set(pair[0]["scheduled"])|set(pair[1]["scheduled"])
        keep=np.array([t not in dropped for t in range(n)])
        for role,trial in zip(roles,pair,strict=True):
            sensor=parent.Sensor()
            tape=trial["demo"][:n]
            keys=np.stack([sensor.observe(row["x"],row["q"],row["ref"]) for row in tape])
            for key,arr in (("keys",keys),("refs",[r["ref"][:5] for r in tape]),
                            ("actions",[r["u"][:5] for r in tape])):
                books[role][key].append(np.asarray(arr)[keep])
        ledger.append(dict(id=card["id"],paired_clocks=n,fit_clocks=int(keep.sum()),
                           full_clocks=[len(v["demo"]) for v in pair],
                           same_controls=all(a['u']==b['u'] for a,b in zip(pair[0]["demo"],pair[1]["demo"]))))
    for role in roles:
        np.savez_compressed(ROOT/f"{role}.npz",**{k:np.concatenate(v) for k,v in books[role].items()})
    _write(ROOT/"practice.json",ledger)


def evaluate(core):
    plan=seal()
    source.motor.worker([core])
    for c in plan["held"]:
        for role,folder in (("direct",None),("carried",parent.ROOT),("clean",ROOT),("disturbed",ROOT)):
            dest=ROOT/f"held-{c['id']}-{role}.json.gz"
            if dest.exists():continue
            shot=plan["shots"][str(c["id"])]
            with patch.object(source,"far",parent.partner):
                if folder is None:
                    row=source.run_one((c,shot,"direct"))
                else:
                    with patch.object(course.actor,"Player",parent.Player):
                        row=course.native(c,shot,folder/f"{role}.npz")
            _write(dest,dict(card=c,summary=row["summary"],role=role,plan=_hash(PLAN),
                             actions=row["record"]["actions"],events=row["record"]["events"],
                             placements=row["record"]["placements"]))
            print(c["id"],role,row["summary"]["legal"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("collect","fit","evaluate"))
    parser.add_argument("--core",type=int,default=3)
    args=parser.parse_args()
    if args.mode=="collect":collect(args.core)
    elif args.mode=="fit":fit()
    else:evaluate(args.core)
