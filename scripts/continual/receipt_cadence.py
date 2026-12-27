"""CL1646. Passive next-batch forecast. All timestamps are in milliseconds."""
from dataclasses import dataclass
from math import isfinite

PERIOD = 1000./30.
MODES = ('always','long','learn','reset','shift','ten')


@dataclass
class Evidence:
    """Extrema across prior deliveries. No future image times or outcomes."""
    short: float = 0.
    long: float = 48.
    lower: float = 0.
    upper: float | None = None
    first: int | None = None
    last: int | None = None
    repeats: int = 0

    def record(self, interval, separation):
        if interval <= 40.:
            self.short = max(self.short,interval)
        else:
            self.long = max(self.long,interval)
            if separation is not None:
                self.first = separation if self.first is None else min(self.first,separation)
                self.last = separation if self.last is None else max(self.last,separation)
                self.repeats += 1

    def bound(self, previous, now, stamp):
        self.lower = max(self.lower,previous-stamp)
        self.upper = now-stamp if self.upper is None else min(self.upper,now-stamp)

    def predict(self, age, since):
        regular = self.repeats >= 2 and self.last-self.first <= 1
        known = regular and self.short > 0 and since is not None and since < self.last
        early = known and since+1 < self.first
        shifted = known and (since+self.first//2) % self.first+1 < self.first
        lag = None if self.upper is None else max(self.lower,self.upper)

        def due(gap):
            return lag is not None and age+PERIOD+1.e-8 >= gap+lag

        return dict(long=due(self.long), learn=due(self.short if early else self.long),
                    shift=due(self.short if shifted else self.long), early=early,
                    lag=lag, contradiction=self.upper is not None and self.lower>=self.upper,
                    regular=regular, since=since)


class Session:
    """Reset absolute clocks between recordings. Keep only learned timing evidence."""
    def __init__(self):
        self.carry = Evidence()
        self.start()

    def start(self, prefix=()):
        self.reset = Evidence()
        self.ten = Evidence()
        self.seen = 0
        self.previous = self.stamp = self.since = None
        for t in prefix:
            self._image(t,None)

    def _image(self, t, now):
        if not isfinite(t) or self.stamp is not None and t <= self.stamp:
            raise ValueError('Non-increasing side stamp')
        if now is not None and t > now:
            raise ValueError('Unavailable side stamp')
        self.seen += 1
        active = (self.carry,self.reset,self.ten) if self.seen <= 10 else (self.carry,self.reset)
        if self.stamp is not None:
            interval = t-self.stamp
            separation = None if self.since is None else self.since+1
            for state in active:
                state.record(interval,separation)
            self.since = 0 if interval > 40. else separation
        if self.previous is not None:
            for state in active:
                state.bound(self.previous,now,t)
        self.stamp = t

    def read(self, now, stamps):
        """Returns one prospective forecast per read containing at least one frame."""
        if not isfinite(now) or self.previous is not None and now <= self.previous:
            raise ValueError('Non-increasing read')
        for stamp in stamps:
            self._image(stamp,now)
        self.previous = now
        if not stamps:
            return None
        age = now-self.stamp
        p = self.carry.predict(age,self.since)
        return dict(p,always=True,read=now,age=age,seen=self.seen,
                    reset=self.reset.predict(age,self.since)['learn'],
                    ten=self.ten.predict(age,self.since)['learn'])
