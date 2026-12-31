"""CL2100. First end-to-end three-way trial on an untouched CL2098 stream."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_continuation95 as base, new_matches98_match as match
from .rally_continuation95 import job,proof,pressure,speed,parent

ROOT=Path("artifacts/cl2100_rally_random")
ROLES=("carry","frozen","reference")
N=24


def controller(key):
    if key=="reference":
        earlier=parent.controller("carry")
        return lambda actor,models:earlier(actor,models[0])
    if key not in ROLES:
        raise ValueError(key)
    return base.learner


@contextmanager
def court(role):
    if role not in ROLES:
        raise ValueError(role)
    if not parent.HIGH:
        raise ValueError("Expected CL2077 carry including rising correction")
    with base.court("carry" if role=="reference" else role) as inputs:
        make=job.player
        def player(k,practice):
            if k not in ROLES:
                raise ValueError(k)
            return make("carry" if k=="reference" else k,practice)

        with (patch.multiple(job,ROLES=ROLES,player=player,controller=controller),
              patch.multiple(proof,ROOT=ROOT,ROLES=ROLES)):
            yield inputs


def declared():
    return match.Study(ROOT,sys.modules[__name__],N,Path(__file__))


def launch():
    study=declared()
    if sys.argv[1]=="seal":
        study.seal()
    elif sys.argv[1]=="play":
        original=job.game.write
        def save(path,row):
            original(path,row)
            print(row["i"],row["role"],row["game"]["returns"],
                  row["after"]["n"],round(row["cpu"],2),flush=True)
        with patch.object(job.game,"write",save):
            study.play()
    elif sys.argv[1]=="verify":
        key=sys.argv[2]
        info=study.verify(key)
        match.write_once(ROOT/f"panel-{key}.json",info)
        print(key,info["median"],info["totals"],info["reply_fraction"],flush=True)
    else:
        raise ValueError(sys.argv[1])


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    launch()
