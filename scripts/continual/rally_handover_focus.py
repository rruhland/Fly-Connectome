"""CL1980. Keep preparation open on short lateral motion and renew the public arrival."""
from pathlib import Path

import numpy as np

from . import rally_handover_release as release
from .rally_handover_release import prior, ROOT, pins

PLAN = ROOT/'FOCUS.md'
LOCK = '2d1e8994fe87a136a1d7000e3115072236d45bd33d3d2fe544727f1cee232fe7'
ROLES = ('base', 'focus', 'clock', 'no_clock', 'exposed', 'held')


class Focus(release.Release):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.expand = self.variant not in ('base', 'clock')
        self.idle = self.skipped and (not self.expand or abs(self.hint[0]) < .05 or self.hint[2] >= .55)
        self.delayed = False

    def posture(self):
        if self.credit is None or self.t-1-self.credit < 14:
            return prior.Move.posture(self)
        if not self.expand:
            return self.home
        if self.t-1-self.credit < 23 and self.variant != 'held':
            return self.home
        self.delayed = True
        if self.variant == 'held':
            return prior.Move.posture(self)
        return super().posture()

    def sight(self, packet):
        age = self.first-self.credit
        if age <= 14 and packet[2] < 1.12 and packet[1] < 1.2:
            direction = int(np.sign(packet[0]+.6*packet[3]))
            if direction == self.side or not self.expand:
                self.direction = direction
                return
        if not self.expand:
            return
        short = age <= 16 and packet[2] < 1.16 and (abs(self.hint[0]) > .17 or packet[1] < .5)
        long = age > 22 and packet[2] < 1.08
        if short or long or age <= 14 and packet[2] < 1.12:
            if self.skipped:
                vote = packet[0]+.55*packet[3]+.35*np.clip(self.hint[0], -.35, .35)
                self.side = int(np.sign(vote))
            self.direction = self.side
            self.bridge = True

    def prepare(self, receipt, packet):
        return super().prepare(receipt, list(packet) if packet is not None else None)

    def low_drive(self, f, pending=False):
        if self.bridge or self.revised is not None:
            return super().low_drive(f, pending)
        return prior.Move.low_drive(self, f, pending)

    def cue(self, f):
        label = prior.Move.cue(self, f)
        if (not self.new or self.idle or self.tall or self.variant == 'no_clock'
                or not self.side or self.side*self.ref[0] <= .40 or self.ref[2] <= -.82):
            return label
        age = self.t-self.first if self.first is not None else 0
        if label == 'low' and self.variant != 'exposed':
            return label
        if age < 4 or (age <= 5 and (f[1] < .78 or f[2] >= .56)):
            self.trigger = max(1, (4 if age < 4 else 6)-age)
            if self.kind == 'rejoin':
                proxy = self.f.copy()
                proxy[0] = self.side*np.clip(abs(proxy[0]), .10, .40)
                proxy[[1, 2, 5]] = np.clip(proxy[[1, 2, 5]], [.84, .33, -1.1], [1.03, .45, .50])
                self.kind, self.drive = self.low_drive(proxy, pending=True)
        return self.kind


def files():
    assert pins([PLAN])[str(PLAN)] == LOCK
    return release.files() | {PLAN, Path(__file__), release.OUT}
