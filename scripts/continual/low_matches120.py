"""CL2120. Matched three-way fresh starts. All issued motions remain causal."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import rally_random100 as earlier,low_return117 as low,witness_cost03_batch as batch
from .rally_random100 import base,match,job,proof,pressure,speed,ROLES

ROOT=Path("artifacts/cl2120_low_matches")
PLAN=ROOT/"PROTOCOL.md"
N=24
LOCK=Path("artifacts/cl2117_low_return/lock.json")


class Controller(low.extend(base.Controller)):
    def step(self,receipt,x,q,ref,view):
        u=super().step(receipt,x,q,ref,view)
        pose=self.active_low
        if pose is not None and pose.use is not None and "low_prior" not in self.current:
            assert self.branch=="low" and len(pose.reader.stroke.frames)==low.K+1
            assert np.isfinite([pose.reader.cost,pose.height]).all()
            self.current.update(low_prior=pose.use,low_error=pose.reader.cost,low_z=pose.height)
        return u


def learner(a,models):
    (((arms,opening),balance),skill)=models
    return Controller(a,*arms,opening=opening,balance=balance,response="hold",wide_skill=skill)


def controller(role):
    if role not in ROLES:
        raise ValueError(role)
    return base.learner if role=="reference" else learner


@contextmanager
def court(role):
    with earlier.court(role) as (deck,practice,models,locked):
        extra={PLAN,Path(__file__),Path(earlier.__file__),Path(low.__file__),LOCK}
        with patch.object(job,"controller",controller),patch.object(proof,"ROOT",ROOT):
            yield deck,practice,models,{**locked,**job.pins(extra)}


def declared():
    return match.Study(ROOT,sys.modules[__name__],N,Path(__file__))


def run():
    study=declared()
    if sys.argv[1]=="seal":
        return study.seal()
    if sys.argv[1]!="play":
        raise ValueError("seal or play")
    original=job.game.write
    def save(path,row):
        original(path,row)
        g=row["game"]
        arms=[r["low_prior"] for r in g["trials"] if "low_prior" in r]
        print(row["i"],row["role"],g["returns"],row["after"]["n"],sum(arms),
                len(arms),len(row["absent"]),round(row["cpu"],2),flush=True)
    with patch.object(job.game,"write",save):
        study.play()


if __name__=="__main__":
    sys.setrecursionlimit(7900)
    run()
