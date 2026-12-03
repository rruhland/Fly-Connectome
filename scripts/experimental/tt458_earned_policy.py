"""Independently evaluate and re-enact the frozen positive opening corrections."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import tt458_opening_practice as lesson
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

prior=lesson.prior
motor=prior.motor
ROOT=lesson.ROOT
PLAN=ROOT/"fresh-plan.json"


class Player(prior.RetainedField):
    def __init__(self,model):
        super().__init__(model["rows"])
        self.directions=np.asarray(model["directions"]);self.volley=None

    def select(self,key):
        delta=self.keys-key
        d=np.sqrt(np.mean(delta[:,:6]**2,axis=1)+.55*np.mean(delta[:,6:]**2,axis=1))
        best=int(np.argmin(d));selected=int(self.labels[best])
        if not selected:return 0
        # Learned first-receive movements can generalize locally. A whole-point
        # intervention must be very close to a previously earned improvement.
        competing=np.min(d[self.labels!=selected])
        bound=min(.55 if selected>2 else .22, .70*competing)
        return selected if d[best]<=bound else 0

    def predict(self,key):
        if self.option is None:
            self.observed=key.copy()
            self.option=self.select(key)
            if self.option>2:self.volley=lesson.Early(self.home,self.directions[self.option-3])
        if self.volley is not None:return self.volley.predict(key)
        if self.option:return self.fields[self.option-1].predict(key)
        return np.zeros(5)


def roster():
    ROOT.mkdir(exist_ok=True)
    return prior.seal(PLAN,Path(lesson.__file__),4581203,6,458)


def play(job):
    c,shot,old,expected=job
    player=Player(_read(lesson.MODEL))
    if old is None:
        baseline=prior.compact(motor.play(motor.WORLD[0],c,shot,"entry",None))
    else:baseline=old
    r=motor.play(motor.WORLD[0],c,shot,"proposal",player)
    out=prior.compact(r)
    if expected is not None and (out["actions"]!=expected["actions"] or out["events"]!=expected["events"]):
        raise ValueError(f"Stored motor skill failed to reproduce its previously achieved game on {c['id']}")
    return dict(id=c["id"],width=c["exposure"],selected=player.option,before=baseline,after=out,
                actions=r["actions"],events=r["events"])


def jobs(stage):
    if stage=="fresh":
        d=roster()
        return [(c,d["shots"][str(c["id"])],None,None) for c in d["assessment"]]
    if stage=="old":
        jobs=[]
        for path,source in ((motor.T.ROOT,"cold"),(motor.continued.ROOT,"previous")):
            d=_read(path/"held-plan.json")
            old={r["id"]:prior.compact(r) for r in _read(path/f"held-{source}.json.gz")["rows"]}
            for i,c in enumerate(d["assessment"]):
                jobs.append((dict(c,exposure="compact",index=i),d["shots"][str(c["id"])],old[c["id"]],None))
        return jobs
    d=prior.seal()
    cases={r["id"]:r for r in _read(lesson.PRACTICE)["rows"]}
    data=[(c,d["shots"][str(c["id"])],cases[c["id"]]["baseline"],
           cases[c["id"]].get("learned",cases[c["id"]]["baseline"])) for c in d["assessment"]]
    for scope in ("practice","held"):
        d=_read(motor.ROOT/f"{scope}-plan.json")
        rewards={r["id"]:r for r in _read(prior.MODEL)["rows"]}
        raw={r["id"]:r for r in _read(motor.ROOT/f"{scope}-physical.json.gz")["rows"]}
        for c in d["assessment"]:
            source=raw[c["id"]];label=rewards.get(c["id"],{}).get("option",0)
            baseline=prior.compact(source["base"])
            expected=prior.compact(source["learned"]) if label else baseline
            data.append((c,d["shots"][str(c["id"])],baseline,expected))
    return data


def run(stage,cores):
    package=_read(lesson.MODEL);player=Player(package)
    assert all(player.select(np.asarray(s["key"]))==s["option"] for s in package["rows"])
    path=ROOT/f"{stage}-games.json.gz"
    out=_read(path) if path.exists() else dict(model=_hash(lesson.MODEL),rows=[])
    if out["model"]!=_hash(lesson.MODEL):raise ValueError("Inconsistent learned memory")
    done={r["id"]:r for r in out["rows"]};roster_jobs=jobs(stage)
    todo=[j for j in roster_jobs if j[0]["id"] not in done]
    if not todo:return
    with get_context("spawn").Pool(len(cores),initializer=motor.worker,initargs=(cores,)) as pool:
        for r in pool.imap_unordered(play,todo,chunksize=1):
            done[r["id"]]=r;out["rows"]=[done[j[0]["id"]] for j in roster_jobs if j[0]["id"] in done];_write(path,out)
            print(stage,len(done),r["id"],r["selected"],r["before"]["grade"]["own"],r["after"]["grade"]["own"],flush=True)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("stage",choices=("seal","rehearsal","fresh","old"));p.add_argument("--cores",type=int,nargs="+",default=[1,3])
    args=p.parse_args()
    if args.stage=="seal":roster()
    else:run(args.stage,args.cores)
