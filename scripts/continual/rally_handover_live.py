"""CL1980. Public continuous controller with an optional replacement for an existing drive."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import rival_games as game, rally_handover_settle as settle
from .rally_handover_settle import Turn, prior


@dataclass(frozen=True)
class Library:
    early: tuple
    high: tuple
    low: object
    wide: object
    revise: tuple
    normal: np.ndarray
    variant: str


def library(files, variant, combined=None):
    """Load acquisition products only. No outcome, challenge or game-specific information."""
    from scripts.experimental import tt1065_rotary_transfer as optical
    from . import rival_games_native as prior_game, rally_rebuild_teacher as archive
    if variant not in settle.ROLES:
        raise ValueError(variant)
    modules = (game, game.fit, settle, prior, prior_game, prior.high, prior.low, prior.low.motor,
               prior.damper, prior.low.motor.urgent, prior.low.motor.legacy, prior.low.motor.legacy.policy,
               prior.endpoint, prior.kernel, prior.arrival_clock, settle.release, archive, optical)
    files.update([Path(__file__), *[Path(m.__file__) for m in modules],
                  optical.MODEL, archive.PRACTICE])
    if combined is None:
        early = prior_game.models(files)
        high = prior.high.load(files)
        wide = prior.endpoint.model(files)
    else:
        early, high, wide = combined.low, combined.high, combined.endpoint
    revise = prior.learn(archive.read(archive.PRACTICE)['games'])
    normal = optical.Arm().coef[-2:, 1].copy()
    return Library(early.early, high, early.low, wide, revise, normal, variant)


class Controller(game.Controller):
    """Use with the existing public overhead view, transcript format and ordinary player."""
    def point(self):
        super().point()
        self.move = None
        self.previous = np.zeros(5)
        self.replacement = None

    def forecast(self, t):
        super().forecast(t)
        hint = self.current['guess']
        self.move = Turn(self.models, self.home, self.ref, self.previous, self.limits, hint,
                         self.models.variant)
        self.replacement = None
        if self.move.idle:
            self.sign = 0
        else:
            self.sign = self.move.side or (1 if self.move.hint[0] >= 0 else -1)
        self.current.update(side=self.sign, high=self.move.early_high)
        return self.sign

    def prepare(self, t, receipt, x, ref):
        return self.move.prepare(receipt, x)

    def existing_drive(self, kind, forecast, reference, q, previous_q, limits):
        """Optionally return a callable (k, packet, ordinary, q, ref) -> five rates."""
        return None

    def cue(self, t, ref, f):
        self.finish = t
        arm = self.move
        self.branch = arm.cue(f)
        if arm.original in ('wide', 'low') and arm.trigger is None:
            self.replacement = self.existing_drive(arm.original, np.asarray(f), ref, self.q, self.previous_q,
                                                    self.limits)
        self.current.update(cue=t, branch=self.branch, original=arm.original,
                            bridge=arm.bridge, ref=ref.tolist(), trigger=arm.trigger)

    def command(self, t, u):
        if self.replacement is not None:
            return self.replacement(t-self.finish, self.packet, u, self.q, self.ref)
        return self.move.command(self.packet, u, self.q, self.ref)

    def step(self, receipt, x, q, ref, view):
        self.packet, self.q, self.ref = x, q[:5], ref[:5]
        u = super().step(receipt, x, q, ref, view)
        self.previous = np.array(u[:5])
        self.previous_q = np.array(self.q)
        return u
