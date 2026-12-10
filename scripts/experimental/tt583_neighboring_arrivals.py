"""Physically vary incoming deliveries around a known movement and learn from nearby trials."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os

import numpy as np

from . import tt571_consolidation as game, tt573_expanded_course as expanded
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

A=expanded.A
T=expanded.T
ROOT=Path("artifacts/tt583_neighboring_arrivals")
PLAN=ROOT/"protocol.json"
DRAW=A.DRAW
MODES=(0,1,2,4)
FAULTS=(6,22,28,36,46,53,58,61)
SEED=5830719


def archive(case, mode):
    return _read(expanded.dest(case, mode))


def seal():
    if PLAN.exists():
        return check()
    previous=expanded.check()
    competing=_read(Path("artifacts/tt582_robust_downstream/protocol.json"))
    prohibited={r["id"] for r in competing["cases"]}
    selected=[previous["practice"][i] for i in FAULTS]
    if {r["id"] for r in selected} & prohibited:
        raise ValueError("Correction family overlaps downstream course")
    for r in selected:
        if archive(r,0)["target"]["legal"] or not any(archive(r,k)["target"]["powered"] for k in MODES[1:]):
            raise ValueError("Expected an actual stock miss and previously earned motor correction")
    paid=[]
    for width in ("compact","lateral"):
        eligible=[r for r in previous["practice"] if r["origin_role"]=="tt553" and
                  r["id"] not in prohibited and r["width"]==width and r["leg"]<=3 and
                  archive(r,0)["target"]["powered"]]
        paid.extend(sorted(eligible,key=lambda r:digest_json([SEED,"keep",r["id"]]))[:2])
    if len(paid)!=4:
        raise ValueError("Insufficient distinct positive controls")
    families=selected+paid
    remainder=[r for r in previous["practice"] if r["id"] not in {c["id"] for c in families}]
    # The unrelated test is drawn independently of correctness or current pay.
    unrelated=sorted((r for r in remainder if r["id"] not in prohibited),
                     key=lambda r:digest_json([SEED,"separate",r["id"]]))[:8]
    other=[r for r in remainder if r["id"] not in {u["id"] for u in unrelated}]
    contrast=sorted(other,key=lambda r:digest_json([SEED,"contrast",r["id"]]))[:24]
    if len(unrelated)!=8 or len(contrast)!=24:
        raise ValueError("Missing equal-dose unrelated practice")
    rng=np.random.default_rng(SEED)
    for i,c in enumerate(families):
        card=_read(Path(c["origin"]))["points"][c["point"]]["card"]
        original=np.asarray(DRAW(card,c["leg"]))
        seeds=rng.integers(1,2**30,size=768)
        possible=np.asarray([DRAW(dict(card,seed=int(s),reply_seed=int(s)),c["leg"]) for s in seeds])
        taken=set()
        variants=[]
        for label,dx in (("fit_left",-.055),("fit_right",.055),
                    ("test_inner",.025*(1 if i%2 else -1)),("test_outer",-.085*(1 if i%2 else -1))):
            desired=original.copy();desired[0]+=dx
            distances=np.sum(((possible-desired)/[.035,.05,.045,.28])**2,axis=1)
            j=next(int(j) for j in np.argsort(distances) if int(j) not in taken)
            taken.add(j)
            variants.append(dict(label=label,seed=int(seeds[j]),target=possible[j].tolist(),intended_dx=dx))
        c["variants"]=variants
    ROOT.mkdir(exist_ok=True)
    files=(Path(__file__),expanded.PLAN,A.skill.MODEL,Path(T.__file__),Path(game.__file__))
    d=dict(families=families, modes=MODES, other_practice=contrast, unrelated=unrelated,
           pins={str(f):_hash(f) for f in files},
           selection="Eight prior stock faults genuinely recoverable with three selected signed directions and four prior paid families, both widths. "
           "Each altered incoming target is an original continuously sampled TT478 request picked by its geometry only, at just the designated receive. "
           "Same original measured serve, earned preceding strokes, opponent and all later requests. No new payoff or actual trajectory selected. "
           "Train center only, center plus two ordinary neighboring deliveries, and equal-budget center plus unrelated practice. "
           "Test two other enrolled incoming requests per family and eight unrelated historical cuts withheld from fitting. "
           "Any lost feed, absent cue, non-reached or unscorable point stays in the denominator. Actor reads only optical/body cue features.")
    _write(PLAN,d)
    return d


def check():
    plan=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in plan["pins"].items()):
        raise ValueError("Changed protocol or motor")
    return plan


def source_path(i,label):
    return ROOT/f"flight-{i:02d}-{label}.json.gz"


def trial_path(i,label,k):
    return ROOT/f"trial-{i:02d}-{label}-{k:02d}.json.gz"


def simulate(plan,i,variant):
    c=plan["families"][i]
    k=c["leg"]
    original=_read(Path(c["origin"]))["points"][c["point"]]
    card=original["card"]
    def draw(current,leg):
        return tuple(variant["target"]) if leg==k else DRAW(current,leg)
    label=variant["label"]
    f=source_path(i,label)
    with patch.object(A.S.C.plan,"DRAW",draw),patch.object(A,"DRAW",draw):
        if not f.exists():
            point=game.episode(card,original["shot"],0,0,game.Policy(None))
            _write(f,dict(complete=True,points=[point],protocol=_hash(PLAN)))
        data=_read(f)
        if data["protocol"]!=_hash(PLAN):
            raise ValueError("Changed flight allocation")
        q=data["points"][0]
        if not q["placements"]["requested"] or len(q["placements"]["requested"])<=k:
            raise ValueError("Failed to preserve the originating physical rally prefix")
        request=q["placements"]["requested"][k]
        if not np.array_equal(request["target"],variant["target"]):
            raise ValueError("Different far target")
        # The same physical outgoing shot must have earned the opportunity to
        # change the opponent's target. Identity is checked up to that strike.
        if k:
            hit=original["placements"]["delivered"][k-1]["near_contact"]
            t=hit["time"]
            before=lambda pt:[e for e in pt["events"] if e["time"]<=t]
            if digest_json(before(original))!=digest_json(before(q)) or original["actions"][:hit["step"]]!=q["actions"][:hit["step"]]:
                raise ValueError("Changed signed approach or physical event before the preceding arm hit")
        result=A.receipts.pair_result(q,k)
        flight=q["placements"]["delivered"]
        if result is None or k>=len(flight) or not flight[k]["near_bounce"] or not flight[k]["far_contact"]:
            _write(ROOT/f"unoffered-{i:02d}-{label}.json",dict(case=c["id"],request=request,reason=q["reason"]))
            return
        d=flight[k]
        case=dict(c,origin=str(f),point=0,early=d["far_contact"]["step"],
                  late=(d["near_contact"] or q["terminal"])["step"],arrival=result["incoming"])
        with patch.object(A.S.M.C.core,"draw",draw), A.S.C.NEAR.local.partner.enabled([]):
            snap=A.snapshot(case)
            if snap is None:
                _write(ROOT/f"no-cue-{i:02d}-{label}.json",dict(case=c["id"],arrival=result["incoming"]))
                return
            motor_source=_read(A.skill.MODEL)
            for mode in MODES:
                dest=trial_path(i,label,mode)
                if dest.exists():
                    continue
                if mode:
                    motor=T.Motor(snap,T.INTENTS[mode],motor_source)
                    with patch.object(A.skill,"direct",motor):
                        record=A.branch(case,"paired",None,{"paired":None},snap)
                else:
                    record=A.branch(case,"zero",None,{},snap)
                    t=record["cut"]["t"]; n=len(record["actual_suffix"])
                    if record["actual_suffix"]!=q["actions"][t:t+n] or record["target"]!=result:
                        raise ValueError("Baseline intervention failed to reproduce new received shot")
                record.update(protocol=_hash(PLAN),id=c["id"],variant=label,intent=mode,
                              requested=variant["target"],actual_bounce=d["near_bounce"]["location"])
                _write(dest,record)


def play(core,part,parts):
    plan=check()
    os.sched_setaffinity(0,{core});A.S.C.worker([core])
    for i,c in enumerate(plan["families"]):
        if i%parts!=part:
            continue
        for v in c["variants"]:
            simulate(plan,i,v)
            print(i,c["id"],v["label"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("seal","play"))
    parser.add_argument("--core",type=int,default=0)
    parser.add_argument("--part",type=int,default=0)
    parser.add_argument("--parts",type=int,default=3)
    args=parser.parse_args()
    seal() if args.task=="seal" else play(args.core,args.part,args.parts)
