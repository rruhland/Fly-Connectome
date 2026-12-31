"""Two streams of complete native games, differing only by the new updates."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import rival_stride63 as old, rival_retarget66_current as update
from .rival_stride63 import DECK,job,proof,pressure,witness

ROOT=Path("artifacts/cl2071_rival_renew")
PLAN=ROOT/"PROTOCOL.md"
ROLES=("carry","fixed")
Controller=update.extend(old.Controller)


def learner(a,model):
    bank,direction=model
    return Controller(a,*bank,opening=direction)


@contextmanager
def court(role):
    if role not in ROLES:
        raise ValueError(role)
    with old.court("carry") as (deck,practice,models,locked):
        original=job.player
        previous=job.state
        def make(key,data):
            if key not in ROLES:
                raise ValueError(key)
            a=original("carry",data)
            a.retarget=update.Memory(writes=key=="carry")
            return a
        def state(a):
            return dict(previous(a),ordinary_rising=a.retarget.signature())
        files={*map(Path,locked),*update.sources(),PLAN,Path(__file__),Path(old.__file__)}
        inputs=deck,practice,models,job.pins(files)
        with (patch.multiple(job,ROOT=ROOT,ROLES=ROLES,player=make,state=state,
                             controller=lambda _:learner,roster=lambda:inputs),
              patch.multiple(proof,ROOT=ROOT,ROLES=ROLES)):
            yield inputs


def run(role):
    with court(role),pressure.clearance.fast.enabled():
        job.run(role)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="verify":
        from . import rival_renew71
        witness.verify(sys.argv[2],rival_renew71)
    else:
        run(sys.argv[1])
