"""Verify the earned later movements with complete games and protected opening traces."""
from argparse import ArgumentParser
from multiprocessing import get_context

import numpy as np

from . import tt461_next_return as study
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT=study.ROOT
PLAN=ROOT/"assessment-plan.json"


class Memory:
    def __init__(self,snapshot):
        self.moves=np.asarray(snapshot["directions"])
        self.wins=snapshot["wins"]
        self.guards=np.asarray(snapshot["protect"])
        self.keys=np.array([x["key"] for x in self.wins])

    def __call__(self,key):
        if not self.wins:return None
        d=study.space(self.keys,key);j=int(d.argmin())
        near=study.space(self.guards,key).min() if len(self.guards) else float("inf")
        return self.moves[self.wins[j]["choice"]] if d[j] < min(.60,.65*near) else None


def enroll():
    ROOT.mkdir(exist_ok=True)
    return study.prior.seal(PLAN,study.MODEL,4611203,9,461)


def point(job):
    c,shot=job;model=_read(study.lesson.MODEL);memory=Memory(_read(study.MODEL));world=study.motor.WORLD[0]
    base=study.play(world,c,shot,study.Later(model,lambda key:None))
    learner=study.Later(model,memory)
    after=study.play(world,c,shot,learner)
    a,b=study.prior.compact(base),study.prior.compact(after)
    def opening_prefix(row):
        offered=False
        for idx,event in enumerate(row["events"]):
            if event["kind"]=="legal_return":
                if event["side"]==-1:
                    offered=True
                elif offered and event["side"]==1:
                    ticks=int(np.ceil(event["time"]/study.motor.MP.DT-1e-6))
                    return row["actions"][:ticks],row["events"][:idx+1]
        return row["actions"],row["events"]
    if digest_json(opening_prefix(base))!=digest_json(opening_prefix(after)):
        raise ValueError("A later correction altered the physical opening")
    return dict(id=c["id"],width=c["exposure"],before=a,after=b,changed=learner.changes,
                exact_loss=study.prior.lost_legal(base,after),actions=after["actions"],events=after["events"])


def run(stage,cores):
    if stage=="course":d=study.prior.seal()
    elif stage=="old":d=study.carried.roster()
    else:d=enroll()
    path=ROOT/f"{stage}-games.json.gz"
    out=_read(path) if path.exists() else dict(model=_hash(study.MODEL),rows=[])
    if out["model"]!=_hash(study.MODEL):raise ValueError("Changed retained memory")
    done={r["id"]:r for r in out["rows"]};cards=d["assessment"]
    jobs=[(c,d["shots"][str(c["id"])]) for c in cards if c["id"] not in done]
    if jobs:
        with get_context("spawn").Pool(len(cores),initializer=study.motor.worker,initargs=(cores,)) as pool:
            for r in pool.imap_unordered(point,jobs,chunksize=1):
                done[r["id"]]=r;out["rows"]=[done[c["id"]] for c in cards if c["id"] in done];_write(path,out)
                print(stage,len(done),r["id"],r["before"]["grade"]["own"],r["after"]["grade"]["own"],flush=True)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("stage",choices=("course","old","fresh"));p.add_argument("--cores",type=int,nargs="+",default=[1,3])
    a=p.parse_args();run(a.stage,a.cores)
