"""CL816. Additional veto for an existing two-view release guard, public inputs only."""
from collections import deque
from statistics import median


class Fall:
    """Check the original onset envelope again on every later distinct mark."""
    def __init__(self, t, ball):
        self.height, self.radius = ball[1:3]
        self.last = self.rest = t
        self.began = self.violation = None
        self.checks = 0
        self.first = self.peak = None

    def observe(self, t, ball):
        if t < self.last:
            raise ValueError('Out-of-order image')
        if not ball or t == self.last:
            return
        self.last = t
        down = (ball[1]-self.height)/self.radius
        if self.began is None:
            if down < .14:
                self.rest = t
                return
            self.began = t
        self.checks += 1
        distance = .020*down
        limit = .003+.5*14*(t-self.rest+.020)**2
        evidence = dict(t=t, rest=self.rest, distance=distance, limit=limit)
        if self.first is None:
            self.first = evidence
        if self.peak is None or distance-limit > self.peak['distance']-self.peak['limit']:
            self.peak = evidence
        if distance > limit and self.violation is None:
            self.violation = evidence

    def record(self):
        return dict(began=self.began, checks=self.checks, first=self.first, peak=self.peak,
                    violation=self.violation)


class Release:
    """Accept only the original grant, on the same read, subject to extra vetoes."""
    def __init__(self):
        self.side = self.wrist = None
        self.decision = None

    def observe(self, now, stamp, ball, wrist, lock, verified):
        if stamp > now or (wrist and wrist['stamp'] > now):
            raise ValueError('Unavailable image')
        if self.decision is not None:
            return self.decision
        if lock is not None:
            self.side = Fall(stamp, lock[:3])
            self.wrist = Fall(wrist['stamp'], wrist['ball'])
        if self.side is not None:
            self.side.observe(stamp, ball)
            if wrist:
                self.wrist.observe(wrist['stamp'], wrist['ball'])
        if verified:
            if self.side is None or self.side.began is None or self.wrist.began is None:
                raise ValueError('Grant without both observed departures')
            side = self.side.violation is None
            hand = self.wrist.violation is None
            self.decision = dict(original=now, side=now if side else None, wrist=now if hand else None,
                                 either=now if side and hand else None)
        return self.decision


class Locks:
    """Reconstruct the CL717 stationary lock from archived public observations."""
    def __init__(self):
        self.recent = deque(maxlen=5)

    def observe(self, now, stamp, ball, face, wrist):
        if stamp > now or (wrist and wrist['stamp'] > now):
            raise ValueError('Unavailable image')
        if (not ball or not face or not wrist or not wrist['ball'] or abs(wrist['stamp']-stamp) > .052
                or now-wrist['stamp'] > .068 or abs(ball[0]-face[0]) >= .75*face[2]):
            self.recent.clear()
            return None
        self.recent.append([stamp, *ball, wrist['ball'][1]])
        if len(self.recent) < 5 or stamp-self.recent[0][0] > .200:
            return None
        _, x, y, r, h = zip(*self.recent)
        radius = median(r)
        if (radius >= 10 and max(max(x)-min(x), max(y)-min(y)) < .18*radius
                and max(h)-min(h) < .35*radius):
            return [median(x), median(y), radius, median(h)]
        return None


def replay(detections):
    """Consume detections up to the first original grant, in receipt order."""
    locks, actor = Locks(), Release()
    count = 0
    for d in detections:
        g = d['gate']
        now, stamp = g['read'], g['stamp']
        lock = locks.observe(now, stamp, d['ball'], d['face'], d['wrist'])
        if 'new_lock' in d and not (g['allowed'] and not g['evidence']):
            assert lock == d['new_lock']
        count += 1
        result = actor.observe(now, stamp, d['ball'], d['wrist'], lock, g['verified'])
        if result is not None:
            assert g['evidence'] and g['allowed'] and g['clearance'] > .1
            for state, earlier in zip((actor.side, actor.wrist), g['continuity'], strict=True):
                assert not earlier['broken'] and state.began == earlier['began']
            return dict(frames=count, grants=result, side=actor.side.record(), wrist=actor.wrist.record())
    return dict(frames=count, grants=dict.fromkeys(('original', 'side', 'wrist', 'either')))
