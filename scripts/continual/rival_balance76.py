"""CL2076. One public high response alongside the existing ordinary adaptation."""
from pathlib import Path
import json

import numpy as np

from . import rival_arc72 as arc

ROOT = Path("artifacts/cl2076_rival_balance")
WEIGHTS = ROOT/"tracking.json"
SHIFT = Path("artifacts/cl159_signed_gap/observations.npz")
ROLES = ("hold", "both")


def sources():
    return {Path(__file__), WEIGHTS, SHIFT, Path(arc.prior.renewed.__code__.co_filename),
            *[Path(m.__file__) for m in (arc, arc.prior, arc.prior.camera, arc.optical,
                                           arc.TRACK, arc.TRACK.flight)]}


def load(files):
    """Read only previously acquired joint tracking and optical kinematics."""
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update({*sources(), Path(body.__file__), body.MODEL})
    weights = np.asarray(json.loads(WEIGHTS.read_bytes())["weights"])
    if weights.shape != (5, arc.TRACK.TAPS) or not np.all(np.isfinite(weights)):
        raise ValueError("invalid tracking weights")
    with np.load(SHIFT) as data:
        return body.Arm(), data["shift"], weights


def extend(base):
    """Wrap the ordinary player with an independently chosen high-drive mode."""
    class Controller(base):
        def __init__(self, *args, balance, response="both", **kwargs):
            if response not in ROLES:
                raise ValueError("expected hold or both")
            super().__init__(*args, **kwargs)
            self.balance = balance
            self.response = response

        def point(self):
            super().point()
            self.high_drive = None

        def cue(self, t, ref, f):
            super().cue(t, ref, f)
            self.high_drive = None
            if self.branch in arc.prior.HIGH:
                self.high_drive = arc.Drive(self.move.tall, self.balance, self.response)

        def command(self, t, u):
            if self.high_drive is None:
                return super().command(t, u)
            if t-self.finish != self.high_drive.k:
                raise ValueError("high drive lost its cue clock")
            return self.high_drive.issue(self.packet)
    return Controller
