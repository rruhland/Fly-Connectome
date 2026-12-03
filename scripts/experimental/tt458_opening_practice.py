"""Practice previously unreturned openings and add actual motor successes to retained experience."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import tt456_retained_returns as prior
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

motor=prior.motor
ROOT=Path("artifacts/tt458_opening_practice")
PRACTICE=ROOT/"practice.json.gz"
MODEL=ROOT/"model.json"
CASES=prior.ROOT/"new-games.json.gz"


def directions():
    # First try motions actually achieved in earlier opening rescues. Then vary
    # the size and sign of joint changes so a different miss can teach a new action.
    old=_read(motor.ROOT/"practice-physical.json.gz")["rows"]
    movement=[np.asarray([z["issued"] for z in row["learned"]["changed"][:8]]).mean(axis=0)
              for row in old if row["base"]["own"]==0 and row["learned"]["own"]>0]
    if len(movement)!=2:raise ValueError("Earlier paid motor experience changed")
    d=np.asarray(movement)
    v=d.mean(axis=0)/np.linalg.norm(d.mean(axis=0))
    bank=[d[0],d[1],.45*v,-.45*v]
    for j in (3,2,0,4,1):
        for sign in (-1.,1.):
            bank.append(np.eye(5)[j]*sign*.52+d[0]*.5)
    return np.array(bank)


class Early:
    def __init__(self,home,action):
        self.home=home
        self.action=action
        self.steps=0
        self.observed=None

    def predict(self,key):
        if self.observed is None:self.observed=key.copy()
        self.steps+=1
        return self.action if self.steps<=10 else np.zeros(5)


def discover(job):
    card,shot,witness=job
    home=motor.Field().home
    world=motor.WORLD[0]
    base=motor.play(world,card,shot,"entry",None)
    assert digest_json(base["actions"])==witness["before"]["actions"]
    incumbent=prior.grade(base)
    first=prior.first_key(base,home)
    result=dict(id=card["id"],key=None if first is None else first.tolist(),old=incumbent,
                baseline=prior.compact(base),trials=[],choice=0)
    if incumbent["opening"]!=0 or first is None:return result
    for j,d in enumerate(directions()):
        actor=Early(home,d)
        tested=motor.play(world,card,shot,"proposal",actor)
        g=prior.grade(tested)
        if not np.array_equal(actor.observed,first):raise ValueError("Different public approach")
        k=prior.arrival(base["events"],base["placements"]["delivered"][0])
        if k!=prior.arrival(tested["events"],tested["placements"]["delivered"][0]):
            raise ValueError("Changed incoming opening before correction")
        trial=dict(option=j+3,grade=g,actions=digest_json(tested["actions"]),events=digest_json(tested["events"]))
        result["trials"].append(trial)
        # A point-winning legal return qualifies immediately, just like an answered return.
        if g["opening"]==1:
            result.update(choice=j+3,learned=prior.compact(tested),tape=tested["actions"],referee=tested["events"])
            break
    return result


def learn(cores):
    ROOT.mkdir(exist_ok=True)
    plan=prior.seal(); records={r["id"]:r for r in _read(CASES)["rows"]}
    assert len(records)==len(plan["assessment"])
    out=_read(PRACTICE) if PRACTICE.exists() else dict(source=_hash(CASES),rows=[])
    if out["source"]!=_hash(CASES):raise ValueError("Changed source")
    done={r["id"]:r for r in out["rows"]}
    jobs=[(c,plan["shots"][str(c["id"])],records[c["id"]]) for c in plan["assessment"] if c["id"] not in done]
    if jobs:
        with get_context("spawn").Pool(len(cores),initializer=motor.worker,initargs=(cores,)) as pool:
            for row in pool.imap_unordered(discover,jobs,chunksize=1):
                done[row["id"]]=row;out["rows"]=[done[c["id"]] for c in plan["assessment"] if c["id"] in done]
                _write(PRACTICE,out)
                print("physical practice",len(done),row["id"],row["old"]["own"],row["choice"],len(row["trials"]),flush=True)
    labels=_read(prior.MODEL)["rows"].copy()
    for c in plan["assessment"]:
        r=done[c["id"]]
        if r["key"] is not None:
            labels.append(dict(id=r["id"],key=r["key"],option=r["choice"],before=r["old"]))
    _write(MODEL,dict(rows=labels,directions=directions().tolist(),source=_hash(PRACTICE)))


if __name__=="__main__":
    parser=ArgumentParser();parser.add_argument("--cores",type=int,nargs="+",default=[1,3])
    learn(parser.parse_args().cores)
