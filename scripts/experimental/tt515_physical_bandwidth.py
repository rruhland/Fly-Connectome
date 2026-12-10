"""Learn the support of a direct feedback fit from actual complete rally scores."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from . import tt514_flight_margin as court
from . import tt503_factored_servo as servo
from . import tt510_court_runtime as speed
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt515_physical_bandwidth")
PLAN = ROOT / "protocol.json"
COUNTS = (16, 60, 192)


class Neighbors:
    def __init__(self, tree, count):
        self.tree = tree
        self.count = count

    def query(self, key, *, k, eps):
        return self.tree.query(key, k=self.count, eps=eps)


class Player(servo.Player):
    def __init__(self, role, count):
        super().__init__(role)
        self.heads = {age:(Neighbors(tree,count),keys,targets)
                      for age,(tree,keys,targets) in self.heads.items()}


def seal():
    ROOT.mkdir(exist_ok=True)
    spec=dict(roster=_hash(servo.PLAN),weights=_hash(servo.WEIGHTS),fit=_hash(Path(__file__)),
              environment=_hash(Path(court.__file__)),counts=list(COUNTS),
              design="Use the original 12 TT503 demonstrations and age-separated fit unchanged. The TT487 "
                     "60-neighbor rule came from a much larger unphased bank. Learn the breadth of the same "
                     "direct interpolation using gradient-free actual rally reward. Try 16/60/192 on each of "
                     "the first 12 TT503 assigned streaks. Original controls and scores are archived; verify "
                     "one physically. Select highest mean log(1+returns), then fewest zeros, then closest to 60. "
                     "Winner must improve typical score with no extra zeros across these 12 to advance. "
                     "Check unchanged choice on TT503's other 12 and all 16 previously played TT507 starts; "
                     "accept only for truly new validation if medians improve without added opening faults. "
                     "These are reused development/replication panels, never counted as a novel milestone test.")
    if PLAN.exists() and _read(PLAN)!=spec:
        raise ValueError("Prior enrollment differs")
    _write(PLAN,spec)


def archived(panel,i):
    if panel=="first":
        return servo.ROOT/f"streak-{i:02d}-phased.json.gz"
    return court.course.ROOT/"transfer"/f"new-{i:02d}-original.json.gz"


def sample(panel,i,count,plan):
    if count==60:
        return _read(archived(panel,i))["returns"]
    path=ROOT/f"{panel}-{i:02d}-k{count}.json.gz"
    if path.exists():
        r=_read(path)
        if r["plan"]!=_hash(PLAN): raise ValueError("Stale result")
        court.match.verify_stream(r,plan,i)
    else:
        r=court.play(i,partial(Player,count=count),plan)
        r.update(plan=_hash(PLAN),k=count)
        _write(path,r)
    return r["returns"]


def summary(scores):
    return dict(scores=scores,median=float(np.median(scores)),zeros=scores.count(0),
                legal=sum(scores),log_reward=float(np.log1p(scores).mean()))


def run(core):
    seal()
    plan=servo.seal()
    with speed.fast_court():
        servo.base.source.motor.worker([core])
        r=court.play(0,servo.Player,plan)
        if digest_json(r["points"])!=digest_json(_read(archived("first",0))["points"]):
            raise ValueError("Stock sentinel changed")
        train={k:[] for k in COUNTS}
        for i in range(12):
            for k in COUNTS:
                train[k].append(sample("first",i,k,plan))
            print("training",i,[train[k][-1] for k in COUNTS],flush=True)
        s={k:summary(scores) for k,scores in train.items()}
        best=max(COUNTS,key=lambda k:(s[k]["log_reward"],-s[k]["zeros"],-abs(k-60)))
        advance=best!=60 and s[best]["median"]>s[60]["median"] and s[best]["zeros"]<=s[60]["zeros"]
        result=dict(training=s,selected=best,advance=advance,plan=_hash(PLAN))
        _write(ROOT/"results.json",result)
        if advance:
            for panel,indices,roster in [("first",range(12,24),plan),("second",range(16),court.course.seal())]:
                comparison={k:summary([sample(panel,i,k,roster) for i in indices]) for k in (60,best)}
                result[panel+"_replication"]=comparison
                _write(ROOT/"results.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core",type=int,default=0)
    run(parser.parse_args().core)
