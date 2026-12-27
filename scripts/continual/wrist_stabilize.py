"""CL1810. Passive public measurements, no scene, schedule, controller or labels."""
from dataclasses import dataclass
from math import isfinite

from . import gripper_line as line

MODES = ('line', 'limited', 'step', 'secant', 'tilt', 'reversed',
         'interval', 'no_speed', 'no_streak')
TOLERANCE = .65
MIN_SPEED = 35.
MIN_STREAK = 1.1


@dataclass(frozen=True)
class Sample:
    stamp: float
    mark: tuple | None
    extent: float | None
    slope: float | None

    def __post_init__(self):
        if not isfinite(self.stamp):
            raise ValueError('Invalid wrist stamp')
        if self.mark is not None and (len(self.mark) != 3 or self.mark[2] <= 0 or
                                      not all(isfinite(x) for x in self.mark)):
            raise ValueError('Invalid orange component')
        if self.extent is not None and not (0. <= self.extent < float('inf')):
            raise ValueError('Invalid extent')
        if self.slope is not None and not -1. <= self.slope <= 1.:
            raise ValueError('Not a vertical major axis')

    @classmethod
    def read(cls, stamp, measured):
        return cls(stamp, tuple(measured['mark']) if measured['mark'] else None,
                   measured['extent'], measured['slope'])

    def public(self):
        return dict(stamp=self.stamp, mark=self.mark, extent=self.extent)

    def usable(self, radius):
        return self.slope is not None and (self.extent or 0.) >= MIN_STREAK*radius


def evaluate(history, sample, read):
    """One observation, including controls. Caller adds the real sample after scoring."""
    if not isfinite(read) or (sample and sample.stamp > read):
        raise ValueError('Unavailable wrist observation')
    if not sample or len(history) < 6 or sample.stamp <= history[-1].stamp:
        return
    prior = [s.public() for s in history]
    hold = line.pause([dict(genuine=s) for s in prior[:6]])
    slope = line.line(hold, prior, (), 'local')
    old = line.check(sample.public(), prior, hold, slope, read)
    if old is None:
        return
    r = float(hold[2])
    a, b = [s for s in history if s.mark][-2:]
    dx, dy = [(sample.mark[i]-b.mark[i])/r for i in (0, 1)]
    speed = (sample.mark[1]-a.mark[1])/((sample.stamp-a.stamp)*r)
    secant = (b.mark[0]-a.mark[0])/(b.mark[1]-a.mark[1])
    u, v = [s.slope if s.usable(r) else slope for s in (b, sample)]
    tilt = .5*(u+v)
    def error(direction):
        return float(abs(dx-dy*direction))
    estimates = dict(line=old['error'], step=error(slope), secant=error(secant),
                     tilt=error(tilt), reversed=error(2*slope-tilt),
                     interval=max(error(.75*u+.25*v), error(.25*u+.75*v)))
    fast = speed >= MIN_SPEED
    streak = old['spread'] >= MIN_STREAK
    accepted = []
    for mode in MODES:
        if mode not in ('line', 'no_speed') and not fast:
            continue
        if mode not in ('line', 'no_streak') and not streak:
            continue
        key = dict(limited='line', no_speed='tilt', no_streak='tilt').get(mode, mode)
        if estimates[key] <= TOLERANCE:
            accepted.append(mode)
    return dict(accepted=accepted, error=estimates, speed=float(speed), streak=float(old['spread']),
                tilt=float(tilt), prior=float(slope), endpoint=[b.usable(r), sample.usable(r)],
                sensitivity=float(abs(u-v)*dy/4.))


def passes(result, mode):
    return bool(result and mode in result['accepted'])
