"""CL2028. Matched native play after a locked opening correction."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import rival_guarded as reference, rival_open_live as opening, rival_guarded_witness as witness
from .rival_guarded import job,proof,pressure

ROOT=Path("artifacts/cl2028_rival_fresh")
RESERVE=ROOT.parent/"tt2436_cl2028_roster"
DECK=RESERVE/"allocation.json"
LOCK=ROOT/"lock.json"
PLAN=ROOT/"PROTOCOL.md"
SEED=32202800
ROLES=("carry","frozen")
Controller=opening.extend(reference.player.Controller)


def learner(ordinary,model):
    previous,direction=model
    return Controller(ordinary,*previous,opening=direction)


@contextmanager
def protocol():
    # Load donor weights before redirecting the old roster functions. Their
    # launch metadata remains inaccessible to the direct controls.
    _,(_,_,old,locked)=reference.library("earlier")
    def library(files):
        files.update({*map(Path,locked),PLAN,Path(__file__),Path(reference.__file__),
                     Path(witness.__file__)})
        return old,opening.load(files)
    with (patch.multiple(job,ROOT=ROOT,RESERVE=RESERVE,DECK=DECK,PLAN=PLAN,LOCK=LOCK,
                         SEED=SEED,ROLES=ROLES,library=library,controller=lambda _:learner),
          patch.multiple(proof,ROOT=ROOT,DECK=DECK,ROLES=ROLES)):
        yield


def check(deck):
    allocation=json.loads(DECK.read_bytes())
    assert allocation["deck"]==deck and allocation["seed"]==SEED and allocation["study"]==str(PLAN)
    stamps=deck["fingerprints"]
    assert len(stamps)==len(set(stamps.values()))==40
    assert not any(91000000<=int(k)<=91099999 for k in stamps)
    for k in range(2433,2436):
        path,=ROOT.parent.glob(f"tt{k}_cl*_roster/allocation.json")
        prior=json.loads(path.read_bytes())["deck"]["fingerprints"]
        assert set(stamps).isdisjoint(prior)
        assert set(stamps.values()).isdisjoint(prior.values())


@contextmanager
def court(role):
    if role not in ROLES:
        raise ValueError(role)
    with protocol():
        inputs=job.roster()
        check(inputs[0])
        with patch.object(job,"roster",lambda:inputs):
            yield inputs


def play(role):
    with court(role),pressure.clearance.fast.enabled():
        job.run(role)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="allocate":
        with protocol():
            job.allocate()
            check(job.roster()[0])
    elif sys.argv[1]=="witness":
        from . import rival_fresh
        witness.verify(sys.argv[2],rival_fresh)
    else:
        play(sys.argv[1])
