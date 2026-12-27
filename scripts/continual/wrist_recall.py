"""CL1779. Recognize old calibration contexts without an explicit switch signal."""
from dataclasses import dataclass, field
from math import dist, isfinite, sqrt
from statistics import median

from .posture_evidence import clip


@dataclass
class Associations:
    """Local observations share a key. The other measurement channels stay global."""

    scales: tuple
    mode: str = 'recall'
    entries: list = field(default_factory=list)

    def __post_init__(self):
        if not self.scales or any(s <= 0 or not isfinite(s) for s in self.scales):
            raise ValueError("Need positive scales")
        if self.mode not in ('recall', 'delete', 'prior', 'pool', 'wrong'):
            raise ValueError("Unknown context rule")

    def key(self, raw):
        if raw is None:
            return None
        if len(raw) != len(self.scales) or not all(map(isfinite, raw)):
            raise ValueError("Invalid descriptor")
        return tuple(x/s for x, s in zip(raw, self.scales, strict=True))

    def retrieve(self, key):
        if self.mode == 'prior':
            return []
        if self.mode == 'pool':
            return [value for _, value in self.entries]
        if key is None:
            return []
        found = [value for old, value in self.entries
                 if (dist(key, old) <= 1.) == (self.mode != 'wrong')]
        if self.mode == 'delete' and not found:
            self.entries.clear()
        return found

    def store(self, key, value):
        if value is None or self.mode == 'prior':
            return
        if not isfinite(value):
            raise ValueError("Invalid teaching signal")
        if key is not None or self.mode == 'pool':
            self.entries.append((key, value))


@dataclass
class Calibration:
    associations: Associations
    vertical: list = field(default_factory=list)
    square: float = 1.
    product: float = 1.
    adjustment: float = 0.
    pending: tuple | None = None

    def read(self, wrist, anchor):
        if self.pending is not None or not isfinite(anchor):
            raise ValueError("Expected one valid preparation per experience")
        key = self.associations.key(wrist)
        self.pending = key, anchor
        offsets = self.associations.retrieve(key)
        n = min(len(offsets), len(self.vertical))
        goal = 0.
        if n:
            gain = 1.+clip(self.product/self.square-1., .35)
            target = (anchor+median(offsets)-median(self.vertical))/gain-anchor
            sigma = sqrt(.2**2+.4**2/n)
            goal = target*target**2/(target**2+sigma**2)
        self.adjustment = clip(self.adjustment+clip(goal-self.adjustment, .8), 1.5)
        return dict(previous=anchor, estimate=anchor+self.adjustment, support=n, shift=self.adjustment)

    def update(self, observation):
        if self.pending is None:
            raise ValueError("Need preparation first")
        key, anchor = self.pending
        if anchor != observation['anchor']:
            raise ValueError("Evidence belongs to a different preparation")
        command, encoder = observation['command'], observation['encoder']
        self.square += command**2
        self.product += command*encoder
        if observation['vertical'] is not None:
            self.vertical.append(observation['vertical'])
        blade = observation['blade']
        if blade is not None:
            self.associations.store(key, blade-encoder-anchor)
        self.pending = None
