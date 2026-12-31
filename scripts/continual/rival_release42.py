"""CL2042. Whole-match use of the acquired CL2034 elbow response."""
from contextlib import contextmanager
from pathlib import Path
import json
import sys
from unittest.mock import patch

from . import rival_guarded as stock, rival_reversal_live as learned, rival_reversal_encoder as enc
from .rival_guarded import job, proof, pressure

ROOT = Path("artifacts/cl2042_rival_release")
PLAN = ROOT / "PROTOCOL.md"
MOVEMENT = enc.ROOT / "movement.json"


class Controller(stock.player.Controller):
    def __init__(self, ordinary, models):
        previous, prior, direction = models
        super().__init__(ordinary, *previous)
        self.elbow = learned.Reversal(prior, direction, "constant")

    def begin(self, sign):
        self.elbow.begin()
        super().begin(sign)

    def point(self):
        self.elbow.stop()
        super().point()

    def cue(self, t, ref, f):
        super().cue(t, ref, f)
        self.elbow.stop()
        if self.branch == "rejoin" and self.move.trigger is None:
            self.elbow.cue(f)

    def command(self, t, u):
        return self.elbow.step(self.packet, self.q, self.ref, super().command(t, u))


def library(panel):
    roster, (deck, practice, previous, pins) = stock.library(panel)
    files = {Path(__file__), PLAN, MOVEMENT, *map(Path, pins),
             *[Path(m.__file__) for m in (stock, enc, learned, learned.arm)]}
    direction = json.loads(MOVEMENT.read_bytes())["direction"]
    return roster, (deck, practice, (previous, enc.prior(files), direction), job.pins(files))


@contextmanager
def court(panel):
    roster, inputs = library(panel)
    with (patch.multiple(job, ROOT=ROOT, DECK=roster, ROLES=pressure.PANELS,
                         roster=lambda: inputs, controller=lambda _: Controller),
          patch.multiple(proof, ROOT=ROOT, DECK=roster, ROLES=pressure.PANELS)):
        yield inputs


def play(panel):
    with court(panel), pressure.clearance.fast.enabled():
        job.run(panel)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1] == "verify":
        from . import rival_guarded_witness as witness, rival_release42
        witness.verify(sys.argv[2], rival_release42)
    elif sys.argv[1] == "score":
        from . import rival_guarded_score as report, rival_release42
        report.run_panel(sys.argv[2], rival_release42)
    else:
        play(sys.argv[1])
