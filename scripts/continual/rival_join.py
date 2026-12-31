"""CL2021. Run or witness complete pressure games from the two development decks."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import rival_guarded_witness as witness, rival_join_live as player, rival_window_blend as blend
from .rival_guarded import pressure, job, proof

ROOT = Path("artifacts/cl2021_rival_join")
PLAN = ROOT/"PROTOCOL.md"


def library(panel):
    deck,(roster,practice,m,locked) = pressure.load(panel)
    files = {Path(__file__),PLAN,*map(Path,locked)}
    for module in (player, player.optics, player.optics.optics, player.inner):
        files.add(Path(module.__file__))
    optical = player.support.library(files)
    strike = blend.prepare(m[1], files)
    return deck,(roster,practice,(m,optical,strike),job.pins(files))


def learner(ordinary, models):
    return player.Controller(ordinary, *models)


@contextmanager
def court(panel):
    roster, inputs = library(panel)
    with (patch.multiple(job,ROOT=ROOT,DECK=roster,ROLES=pressure.PANELS,roster=lambda:inputs,
                         controller=lambda _:learner),
          patch.multiple(proof,ROOT=ROOT,DECK=roster,ROLES=pressure.PANELS)):
        yield inputs


def play(panel):
    with court(panel), pressure.clearance.fast.enabled():
        job.run(panel)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="witness":
        from . import rival_join
        witness.verify(sys.argv[2],rival_join)
    else:
        play(sys.argv[1])
