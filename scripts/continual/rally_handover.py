"""CL1980. Keep an ambiguous response open until an inward observation."""
from dataclasses import dataclass

import numpy as np

from . import rival_reach_transfer as low, rival_damping as damper, rival_endpoint_native as endpoint
from . import rally_extension_live as high, high_window_player as kernel, arrival_clock

OPTION = (1., False, 0., -.05)
SCALE = np.array([.18, .17, .16, .6, .8, 1., .30, .30, .30])


def glimpse(packet):
    if packet is None or packet[4] >= -.85 or packet[1] <= arrival_clock.PLANE:
        return None
    try:
        f = arrival_clock.flight(packet)[0]
    except ValueError:
        return None
    if not .07 < f[2] < .67:
        return None
    return f, np.r_[f, packet[:3]]/SCALE


def learn(games, leave=None):
    """Map a fresh inward packet to a later visible arrival observed in earlier practice."""
    samples = []
    for i, g in enumerate(games):
        if i == leave:
            continue
        obs = g['points'][0]['obs']
        for prev, request in zip(g['requests'], g['requests'][1:]):
            t = request['tick']
            at = next(k for k in range(prev['tick']+1, t+1) if obs[k][0])
            first = next(k for k in range(at, t+1) if obs[k][1] and obs[k][1][4] < -.85)
            target = arrival_clock.measurement(x[1] for x in obs[t:t+46])
            if target is None or target[1][1] > 1.18:
                continue
            for k in range(first+4, min(first+7, t+target[0])):
                result = glimpse(obs[k][1])
                if result is None:
                    continue
                raw, feature = result
                label = target[1].copy()
                label[2] += (t-k)/60.
                samples.append((feature, label-raw))
                break
    return tuple(np.asarray(x) for x in zip(*samples, strict=True))


def renew(weights, packet):
    result = glimpse(packet)
    if result is None:
        return None
    raw, x = result
    residual = kernel.readout(weights[0]-x, weights[1], count=24, regularity=.35)
    return raw+np.clip(residual, -np.array([.04, .05, .04, .22, .42, .42]),
                       np.array([.04, .05, .04, .22, .42, .42]))


@dataclass(frozen=True)
class Library:
    early: tuple
    high: tuple
    low: object
    wide: object
    revise: tuple


class Move:
    def __init__(self, library, home, initial, previous, limits, hint, variant):
        self.model, self.variant = library, variant
        self.home = np.asarray(home[:5])
        self.limits = limits[:, :5]
        self.step, self.lo, self.hi = self.limits
        self.ref = np.asarray(initial[:5])
        self.last = np.asarray(previous[:5])
        self.hint = np.zeros(6) if hint is None else np.asarray(hint)
        self.side = low.choice(hint)
        self.early_high = high.use(hint)
        self.new = variant != 'base'
        self.skipped = not self.side and not self.early_high
        self.idle = self.skipped and not self.new
        self.tall = (high.High(library.high, home, initial, previous, limits, hint) if self.early_high else None)
        self.ramp = damper.Ramp('filter', self.ref, self.limits, self.last)
        self.t = 0
        self.credit = self.first = self.inward = None
        self.direction = 0
        self.bridge = False
        self.trigger = None
        self.kind = None
        self.revised = self.after = None

    def posture(self):
        if self.skipped:
            side = np.clip(self.hint[0]/.12, -1., 1.)
            return self.home+np.array([.39*side, .76, .96, -.26, .25*side])
        return self.home+np.array([.55*self.side, .68, 1.15, -.08, .25*self.side])

    def sight(self, packet):
        since = self.first-self.credit
        original = since <= 14 and packet[2] < 1.12 and packet[1] < 1.2
        estimate = packet[0]+.6*packet[3]
        side = int(np.sign(estimate))
        if not self.new or original and side == self.side:
            if original:
                self.direction = side
            return
        if packet[2] < 1.16:
            self.direction = int(np.sign(estimate+.6*self.hint[0]))
            self.bridge = True
            if self.skipped:
                self.side = self.direction
        elif since >= 16 and packet[2] > 1.19:
            hint = np.array([self.hint[0], 1.2])
            self.tall = high.High(self.model.high, self.home, self.ref, self.last, self.limits, hint)
            a = self.tall.arm
            a.credit, a.t = self.credit, self.first
            self.bridge = True

    def save(self, u):
        self.ref = np.clip(self.ref+self.step*u, self.lo, self.hi)
        self.last = np.asarray(u)
        return u

    def prepare(self, receipt, packet):
        k = self.t
        self.t += 1
        if self.tall is not None:
            return self.save(self.tall.prepare(receipt, packet))
        if receipt and self.credit is None:
            self.credit = k
        if self.credit is None:
            return self.save(self.ramp.issue(self.posture(), .48))
        if self.first is None and packet is not None and packet[4] < -.85:
            self.first = k
            self.inward = packet
            self.sight(packet)
            if self.tall is not None:
                return self.save(self.tall.prepare(receipt, packet))
        target = self.home
        if self.first is None and k-self.credit < (38 if self.new else 14):
            target = self.posture()
        elif self.first is not None and self.direction and self.direction == self.side:
            if k-self.first < (14 if self.bridge else 9):
                target = self.home+np.array([1.15*self.side, .75, 1.36, -.07, .87*self.side])
        return self.save(np.clip((target-self.ref)/self.step, -.65, .65))

    def low_drive(self, f, pending=False):
        aligned = self.side*f[0] > 0
        if low.motor.urgent.low(f) and aligned:
            return 'low', low.motor.legacy.policy.approach(self.model.low.code(f), self.ref, self.limits)
        if low.wide.wider(self.ref, f) or (pending and aligned):
            return 'wide', self.model.wide.issue(f, self.ref, self.limits, OPTION)
        return 'rejoin', None

    def cue(self, f):
        self.f = np.asarray(f)
        self.k = 0
        if self.idle:
            self.kind = 'skip'
        elif self.tall is not None:
            self.kind = self.tall.cue(self.f)
        else:
            self.kind, self.drive = self.low_drive(self.f)
            self.gap = (self.ref-self.home)/self.step
            short = self.first is not None and self.t-self.first < 4
            stale = self.kind == 'rejoin' or self.variant == 'refresh' and self.kind == 'wide'
            if (self.variant in ('correct', 'refresh') and short and stale
                    and self.side and self.side*self.ref[0] > .45 and self.ref[2] > -.73):
                self.trigger = 4-(self.t-self.first)
                if self.kind == 'rejoin':
                    proxy = self.f.copy()
                    proxy[0] = self.side*np.clip(abs(proxy[0]), .10, .40)
                    proxy[[1, 2, 5]] = np.clip(proxy[[1, 2, 5]], [.84, .33, -1.1], [1.03, .45, .50])
                    self.kind, self.drive = self.low_drive(proxy, pending=True)
        return self.kind

    def command(self, packet, ordinary, q, ref):
        if self.idle:
            return ordinary
        if self.tall is not None:
            return self.tall.command(packet, ordinary, q, ref)
        k = self.k
        self.k += 1
        if self.trigger is not None and self.revised is None and self.trigger <= k <= self.trigger+2:
            x = renew(self.model.revise, packet)
            if x is not None and self.side*x[0] > .05 and .7 < x[1] < 1.17:
                self.revised = k
                self.after = x.tolist()
                self.kind, self.drive = self.low_drive(x, pending=True)
        if self.kind == 'rejoin':
            if abs(self.gap).max() < 1.e-10:
                return ordinary
            u = np.clip(ordinary-self.gap, -.8, .8)
            self.gap += u-ordinary
            return self.save(u)
        i = k-(self.revised or 0)
        return self.save(self.drive[i] if i < len(self.drive) else np.zeros(5))
