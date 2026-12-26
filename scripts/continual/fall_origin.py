"""CL1635. Estimate the vertical origin of a fall from delivered positions alone."""
from collections import deque
from statistics import mean, median

GRAVITY = 9.81
MIDPOINT_M = .015
METHODS = ('side', 'wrist', 'mean', 'fit')


def intercept(points):
    """Least squares with fixed acceleration, in meters down. Two samples give a chord."""
    mid = mean(t for t, d in points)
    xs = [t-mid for t, d in points]
    zs = [d-.5*GRAVITY*x*x for x, (_, d) in zip(xs, points, strict=True)]
    v = sum(x*z for x,z in zip(xs,zs,strict=True))/sum(x*x for x in xs)
    return mean(zs)-v*v/(2*GRAVITY)


class View:
    """Public camera marks only. A new stable window resets the departure."""
    def __init__(self):
        self.last = float('-inf')
        self.pause = deque(maxlen=5)
        self.fall = deque(maxlen=3)
        self.rest = None

    def observe(self, now, stamp, mark):
        if not self.last < stamp <= now:
            raise ValueError('Unordered or unavailable observation')
        self.last = stamp
        if mark is None or mark[2] < 8.:
            self.pause.clear()
            return
        self.pause.append((stamp, *mark))
        if len(self.pause) == 5 and stamp-self.pause[0][0] <= .21:
            _, x, y, radii = zip(*self.pause)
            radius = median(radii)
            if max(max(x)-min(x), max(y)-min(y)) < .18*radius:
                self.rest = median(y), radius
                self.fall.clear()
                return
        if self.rest is None:
            return
        dy = (mark[1]-self.rest[0])/self.rest[1]
        if dy < .14:
            self.fall.clear()
            return
        d = .020*dy
        if self.fall:
            t, prior = self.fall[-1]
            if d <= prior or not .012 <= stamp-t <= .085:
                self.fall.clear()
        self.fall.append((stamp, d))

    def estimates(self, now):
        if not self.fall or now-self.fall[-1][0] > .068:
            return None, None, None
        z = list(self.fall)
        return (intercept(z[-2:]) if len(z) >= 2 else None,
                intercept(z) if len(z) == 3 else None, z[-1][1])


class Witness:
    def __init__(self):
        self.side = View()
        self.wrist = View()
        self.last = float('-inf')

    def read(self, now, side, wrist):
        if now <= self.last:
            raise ValueError('Unordered read')
        self.last = now
        for stream, batch in ((self.side, side), (self.wrist, wrist)):
            for frame in batch:
                stream.observe(now, frame['t'], frame['mark'])
        a, fit, d = self.side.estimates(now)
        b, _, _ = self.wrist.estimates(now)
        return dict(side=a, wrist=b, mean=None if a is None or b is None else .5*(a+b),
                    fit=fit, displacement=d)
