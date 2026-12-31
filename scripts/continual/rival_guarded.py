"""CL2017. Both common games and public action regeneration with a new joint decoder."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import rival_pressure_games as pressure,rival_floor_live as player
from .rival_pressure_games import job,proof

ROOT=Path("artifacts/cl2017_rival_guarded")
PLAN=ROOT/"PROTOCOL.md"


def library(panel):
    deck,(roster,practice,m,locked)=pressure.load(panel)
    files={Path(__file__),PLAN,*map(Path,locked)}
    optical=player.library(files)
    return deck,(roster,practice,(m,optical),job.pins(files))


def learner(ordinary,models):
    return player.Controller(ordinary,*models)


@contextmanager
def court(panel):
    roster,inputs=library(panel)
    with (patch.multiple(job,ROOT=ROOT,DECK=roster,ROLES=pressure.PANELS,roster=lambda:inputs,
                         controller=lambda _:learner),
          patch.multiple(proof,ROOT=ROOT,DECK=roster,ROLES=pressure.PANELS)):
        yield inputs


def run(panel):
    with court(panel),pressure.clearance.fast.enabled():
        job.run(panel)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run(sys.argv[1])
