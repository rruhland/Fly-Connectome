"""Transfer earned motor responses across physical far paddle mounting changes."""
from argparse import ArgumentParser
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from . import tt474_carried_rally_course as course
from .tt29_rally_physics import mujoco
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path("artifacts/tt477_paddle_mount")
PLAN=ROOT/"protocol.json"
M=course.M
ORIGINAL=course.Field


class RangeField(ORIGINAL):
    def __init__(self,book,override=None):
        super().__init__(book,override)
        self.moves=np.concatenate((self.moves,.55*self.moves,1.45*self.moves))


@contextmanager
def mount(arena,angle):
    geom=arena.model.geom("rival_racket").id
    original=arena.model.geom_quat[geom].copy()
    same=int(arena.model.geom_sameframe[geom])
    turn=np.deg2rad(angle)*.5
    delta=np.array([np.cos(turn),np.sin(turn),0.,0.])
    quat=np.empty(4)
    mujoco.mju_mulQuat(quat,original,delta)
    try:
        arena.model.geom_sameframe[geom]=0
        arena.model.geom_quat[geom]=quat
        mujoco.mj_forward(arena.model,arena.data)
        yield
    finally:
        arena.model.geom_quat[geom]=original
        arena.model.geom_sameframe[geom]=same
        mujoco.mj_forward(arena.model,arena.data)


def seal():
    ROOT.mkdir(exist_ok=True)
    source=course.checkpoint(course.WAVES-1)
    pins={str(f):_hash(f) for f in (source,course.PLAN,Path(__file__),Path(course.opponent.__file__))}
    if PLAN.exists():
        plan=_read(PLAN)
        if pins!=plan["pins"]:raise ValueError("Changed inherited motor memory or protocol")
        return plan
    deck=course.seal()
    origins=[1,3,2,5]
    train=[dict(card=deck["course"][j],angle=a,group="practice") for j in origins[:2] for a in (-1.2,-.45,.45,1.2)]
    train.extend(dict(card=deck["course"][j],angle=a,group="practice") for j in origins[2:] for a in (-.45,1.2))
    np.random.default_rng(4771204).shuffle(train)
    held=[dict(card=deck["course"][j],angle=a,group="adjacent") for j in origins[:2] for a in (-1.75,-.85,.85,1.75)]
    held.extend(dict(card=c,angle=(-1.75,-.85,.85,1.75)[i%4],group="different_launch")
                for i,c in enumerate(deck["transfer"][:8]))
    plan=dict(pins=pins,train=train,held=held,shots=deck["shots"],prior=str(source),
              setup="Rotate the far solid disk about its local x axis for the whole game. The actor cannot see the angle. "
              "Practice at known and previously failed launch origins, up to four physical alternatives per failed "
              "opening. Test retained skill and additions separately on new angles at practiced and unrelated origins. "
              "All starts, failed attempts and absent feeds remain recorded. This is a physics variation study.")
    _write(PLAN,plan)
    return plan


def play(row,book,override=None):
    card=row["card"]
    shot=_read(PLAN)["shots"][str(card["id"])]
    with mount(M.WORLD[0][0],row["angle"]),patch.object(course,"Field",RangeField):
        return course.play(card,shot,book,override)


def describe(game):
    return dict(**course.compact(game),moves=[c["move"] for c in game["cues"]],
                first_bounce=game["placements"]["delivered"][0]["near_bounce"] if game["offers"] else None)


def options(key,book,current):
    n=len(course.motor_skill.lesson.directions())
    ranked=course.order(key,book,0)
    all_moves=[]
    for j in ranked[:2]:
        j=j%n
        all_moves.extend((j,j+n,j+2*n))
    return [j for j in dict.fromkeys(all_moves+ranked) if j!=current][:4]


def train(plan,core):
    M.worker([core])
    path=ROOT/"practice.json.gz"
    prior=_read(Path(plan["prior"]))["book"]
    out=_read(path) if path.exists() else dict(plan=_hash(PLAN),book=prior,rows=[])
    if out["plan"]!=_hash(PLAN):raise ValueError("Invalid resumed course")
    for row in plan["train"][len(out["rows"]):]:
        game=play(row,out["book"])
        info=dict(spec=row,before=describe(game),trials=[],won=False)
        if game["offers"]:
            cue=next((z for z in game["cues"] if z["index"]==1),None)
            if cue is not None and game["offers"][0]["legal"]:
                out["book"]=course.add(out["book"],[dict(key=cue["key"],move=cue["move"])])
            elif cue is not None:
                for j in options(cue["key"],out["book"],cue["move"]):
                    alt=play(row,out["book"],(np.asarray(cue["key"]),j))
                    if (alt["actions"][:cue["tick"]]!=game["actions"][:cue["tick"]] or
                            not course.earlier.same_feed(game,alt)):
                        raise ValueError("Changed original incoming shot before matched trial")
                    paid=alt["offers"][0]["legal"]
                    info["trials"].append(dict(option=j,after=describe(alt),paid=paid))
                    if paid:
                        out["book"]=course.add(out["book"],[dict(key=cue["key"],move=j)])
                        info.update(won=True,actions=alt["actions"],events=alt["events"])
                        break
        out["rows"].append(info)
        _write(path,out)
        print("practice",len(out["rows"]),row["card"]["id"],row["angle"],info["before"]["opening"],info["won"],flush=True)


def job(args):
    row,prior,new=args
    roles={}
    for role,book in (("bare",[]),("prior",prior),("updated",new)):
        g=play(row,book)
        roles[role]=dict(**describe(g),commands=g["actions"],events_native=g["events"])
    return dict(spec=row,roles=roles)


def assess(plan,cores):
    data=_read(ROOT/"practice.json.gz")
    if len(data["rows"])!=len(plan["train"]):raise ValueError("Incomplete training")
    prior=_read(Path(plan["prior"]))["book"]
    path=ROOT/"held.json.gz"
    out=_read(path) if path.exists() else dict(checkpoint=_hash(ROOT/"practice.json.gz"),rows=[])
    if out["checkpoint"]!=_hash(ROOT/"practice.json.gz"):raise ValueError("Changed checkpoint")
    args=[(r,prior,data["book"]) for r in plan["held"][len(out["rows"]):]]
    with get_context("spawn").Pool(len(cores),initializer=M.worker,initargs=(cores,)) as workers:
        for r in workers.imap(job,args):
            out["rows"].append(r)
            _write(path,out)
    results={}
    for group in ("adjacent","different_launch"):
        part=[r["roles"] for r in out["rows"] if r["spec"]["group"]==group]
        results[group]={}
        for name in ("bare","prior","updated"):
            scores=[r[name]["own"] for r in part]
            results[group][name]=dict(total=sum(scores),median=median(scores),paid_openings=sum(r[name]["opening"] for r in part),
                                      no_feeds=sum(r[name]["offers"]==0 for r in part),scores=scores)
    _write(ROOT/"results.json",results)


def parity(plan):
    M.worker([1])
    c=plan["train"][0]["card"]
    game=play(dict(card=c,angle=0.),[])
    expected=_read(course.bank.ROOT/"candidate"/f"{c['index']:03d}.json.gz")["point"]
    if (digest_json(game["actions"])!=digest_json(expected["actions"]) or
        digest_json(game["events"])!=digest_json(expected["events"])):
        raise ValueError("Unrotated mount did not reproduce the physical benchmark")
    altered=play(dict(card=c,angle=1.2),[])
    a=describe(game)
    b=describe(altered)
    if a["first_bounce"]==b["first_bounce"]:raise ValueError("Rotation made no measurable difference")
    _write(ROOT/"mount-check.json",dict(id=c["id"],baseline=a,changed=b))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","train","assess"))
    parser.add_argument("--cores",type=int,nargs="+",default=[0])
    args=parser.parse_args()
    plan=seal()
    if args.mode=="check":parity(plan)
    elif args.mode=="train":train(plan,args.cores[0])
    else:assess(plan,args.cores)
