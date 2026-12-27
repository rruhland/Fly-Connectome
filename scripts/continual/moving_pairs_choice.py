"""CL1732 direct ending selection at the public cue, with no simulation imports."""
import numpy as np

from . import moving_pairs, rim_target


class Ending:
    """Supply current and first-packet references, and one observed award per call."""

    def __init__(self, bank, arm, shift, budget, limits, pairs):
        self.bank, self.arm, self.shift = bank, arm, shift
        self.budget, self.limits = budget, limits
        self.learner = moving_pairs.Receipt(pairs, 'online')
        self.pending = None

    def choose(self, forecast, first, current, increment):
        """Return an optional replacement for the ordinary rate sequence."""
        if self.pending is not None:
            raise RuntimeError('Awaiting prior award')
        info = rim_target.inputs(self.bank, self.arm, self.shift, forecast, first, self.limits)
        gap = float(np.linalg.norm(info[-1][0]))
        tape, radius = None, None
        if gap > .055:
            tape, radius = moving_pairs.correct(
                forecast, current, increment, first, info[0], self.budget,
                self.limits, self.arm, self.shift)
        use, p, q = self.learner.decide(gap, radius)
        self.pending = (use, radius if use else gap)
        return tape if use else None, (p, q), tape

    def observe(self, won):
        if self.pending is None:
            raise RuntimeError('No outstanding decision')
        self.learner.observe(*self.pending, won)
        self.pending = None
