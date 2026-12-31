"""CL1980. Keep a waiting branch open while the camera supports lateral motion."""
from pathlib import Path
import sys

import numpy as np

from . import rally_handover_range as dev
from .rally_handover_range import prior, ROOT, pins, release

PLAN = ROOT/'SETTLE.md'
LOCK = '40b7a8bb0bbf6f903b27ce2949026bfedb6aa62acf298c0dd724bbf62323281a'
ROLES = ('base', 'settle', 'stale', 'no_clock', 'early', 'damped')


class Turn(prior.Move):
    """Start on recovery +8, observe preparation until cue, issue the first drive rate at cue."""
    def __init__(self, library, ready, initial, previous, limits, hint, variant):
        super().__init__(library, ready, initial, previous, limits, hint, variant)
        self.normal = getattr(library, 'normal', release.Release.normal)
        self.original = None
        self.older = None
        if self.side and self.new:
            self.older = prior.Move(library, ready, initial, previous, limits, hint, 'base')
        weak = abs(self.hint[0]) < (.05 if self.hint[1] < 1.10 else .10)
        self.idle = self.skipped and (not self.new or weak or self.hint[2] >= .55)
        self.late = self.new and variant != 'early' and (not self.skipped or abs(self.hint[0]) >= .10)

    def posture(self):
        if self.credit is None or self.t-1-self.credit < 14:
            return super().posture()
        if not self.late or self.t-1-self.credit < 22:
            return self.home
        side = np.clip(self.hint[0]/.12, -1., 1.)
        target = self.home+np.array([.47*side, .64, 1.07, -.10, .28*side])
        if self.variant == 'damped':
            ramp = prior.damper.Ramp('brake', self.ref, self.limits, self.last)
            return self.ref+self.step*ramp.issue(target, .65)
        return target

    def sight(self, packet):
        k = self.first-self.credit
        old = k <= 14 and packet[2] < 1.12 and packet[1] < 1.2
        direction = int(np.sign(packet[0]+.6*packet[3]))
        if not self.new or old and direction == self.side:
            if old:
                self.direction = direction
            return
        short = k <= 16 and packet[2] < 1.19 and (abs(self.hint[0]) > .17 or packet[1] < .5)
        long = self.late and k > 22 and (packet[2] < 1.08 or packet[2] < 1.14 and packet[5] < -.25)
        if short or long or old:
            if self.skipped:
                vote = packet[0]+.55*packet[3]+.35*np.clip(self.hint[0], -.35, .35)
                self.side = int(np.sign(vote))
            self.direction = self.side
            self.bridge = True

    def prepare(self, receipt, packet):
        if self.older is not None:
            self.older.prepare(receipt, packet)
        if (self.bridge and self.first is not None and self.first+4 <= self.t <= self.first+6
                and packet is not None):
            fresh = prior.glimpse(packet)
            if fresh is not None and fresh[0][0]*self.side < .075:
                self.direction = 0
        return super().prepare(receipt, packet)

    def low_drive(self, f, pending=False):
        protected = self.original in ('low', 'wide') and self.revised is None
        kind, drive = super().low_drive(f, pending or protected)
        if protected or kind != 'wide' or not (self.bridge or self.revised is not None):
            return kind, drive
        goal = self.model.wide.read(f, self.ref, *prior.OPTION)
        return kind, release.tilt(goal, self.normal, self.ref, self.limits, .415)

    def cue(self, f):
        if self.older is not None:
            self.original = self.older.cue(f)
        label = super().cue(f)
        if not self.new or self.idle or self.tall or self.variant == 'no_clock':
            return label
        if self.original in ('low', 'wide') and self.variant != 'stale':
            assert label == self.original
            return label
        if (not self.side or self.direction != self.side or self.side*self.ref[0] <= .40
                or self.ref[2] <= -.82):
            return label
        age = self.t-self.first
        if age < 4 or (age <= 5 and (f[1] < .78 or f[2] >= .56)):
            self.trigger = max(1, (4 if age < 4 else 6)-age)
            if label == 'rejoin':
                proxy = self.f.copy()
                proxy[0] = self.side*np.clip(abs(proxy[0]), .10, .40)
                proxy[[1, 2, 5]] = np.clip(proxy[[1, 2, 5]], [.84, .33, -1.1], [1.03, .45, .50])
                self.kind, self.drive = self.low_drive(proxy, pending=True)
        return self.kind

    def command(self, packet, ordinary, q, ref):
        if self.trigger is not None and self.revised is None and self.trigger <= self.k <= self.trigger+2:
            fresh = prior.renew(self.model.revise, packet)
            gap = .09 if self.original in ('low', 'wide') else .045
            if fresh is not None and abs(fresh[2]+self.k/60.-self.f[2]) < gap:
                self.trigger = None
        return super().command(packet, ordinary, q, ref)


def files():
    assert pins([PLAN])[str(PLAN)] == LOCK
    return dev.files() | {Path(__file__), PLAN, *[dev.path(i) for i in dev.DEV]}


def path(panel):
    return ROOT/('settle_%d.json.gz'%panel)


if __name__ == '__main__':
    sys.setrecursionlimit(7200)
    dev.campaign(dev.DEV, path, files(), Turn, ROLES)
