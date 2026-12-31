"""CL1980. Broaden the supported waiting and approach interval."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rally_handover_joint as joint
from .rally_handover_joint import match, focus
from .rally_handover_focus import prior, ROOT, pins, release

PLAN = ROOT/'RANGE.md'
LOCK = 'a425422564b1f3b2de68edb43dd22e03b818244554da2909a0ae56e9a17ba845'
ROLES = ('base', 'range', 'no_clock', 'full_clock', 'high', 'linger')
DEV = (909, 914, 1979)


class Range(focus.Focus):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        if self.skipped and self.hint[1] >= 1.10 and abs(self.hint[0]) < .10:
            self.idle = True
        self.old_drive = False

    def posture(self):
        if not self.expand or self.credit is None:
            return super().posture()
        k = self.t-1-self.credit
        if k < 14:
            return super().posture()
        if self.variant == 'linger' and k < 17:
            return prior.Move.posture(self)
        if k < 22:
            return self.home
        side = np.clip(self.hint[0]/.12, -1., 1.)
        return self.home+np.array([.47*side, .64, 1.07, -.10, .28*side])

    def sight(self, packet):
        super().sight(packet)
        if not self.new or self.direction:
            return
        k = self.first-self.credit
        short = k <= 16 and packet[2] < 1.19 and (abs(self.hint[0]) > .17 or packet[1] < .5)
        late = k > 22 and packet[2] < 1.14 and packet[5] < -.25
        if short or late:
            if self.skipped:
                self.side = int(np.sign(self.hint[0]))
            self.direction = self.side
            self.bridge = True

    def low_drive(self, f, pending=False):
        label, drive = super().low_drive(f, pending)
        if (self.new and label == 'rejoin' and prior.low.wide.area(f) and self.side*f[0] > .08
                and self.side*self.ref[0] > .22 and self.ref[2] > -.87):
            self.bridge = True
            return super().low_drive(f, True)
        return label, drive

    def late_high(self, f):
        if self.first is None or self.first-self.credit < 16 or self.inward[2] < 1.13:
            return False
        return self.inward[1] < .62 and 1.11 < f[1] and abs(f[0]) > .055

    def high_start(self, f):
        self.tall = prior.high.High(self.model.high, self.home, self.ref, self.last, self.limits, [f[0], 1.21])
        arm = self.tall.arm
        arm.forward = arm.choose(f)
        arm.proposal = np.zeros((0, 5))
        arm.predicted = np.asarray(f)
        return self.tall.cue(f)

    def cue(self, f):
        label = prior.Move.cue(self, f)
        if not self.new or self.idle or self.tall:
            return label
        if self.variant == 'high' and self.late_high(f):
            self.kind = self.high_start(f)
            return self.kind
        if (self.variant == 'no_clock' or not self.side or self.side*self.ref[0] <= .22
                or self.ref[2] <= -.87):
            return label
        self.old_drive = not self.bridge and label != 'rejoin'
        age = self.t-self.first if self.first is not None else 0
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
            gap = .09 if self.old_drive and self.variant != 'full_clock' else .045
            if fresh is not None and abs(fresh[2]+self.k/60.-self.f[2]) < gap:
                self.trigger = None
        return prior.Move.command(self, packet, ordinary, q, ref)


def files():
    assert pins([PLAN])[str(PLAN)] == LOCK
    return focus.files() | {Path(__file__), PLAN, Path(match.__file__), Path(joint.__file__),
                            *[match.path(i) for i in DEV]}


def path(panel):
    return ROOT/('range_%d.json.gz'%panel)


def campaign(selected, location, required, player, roles):
    models = match.pilot.Models(required)
    with match.env.court(required) as court, patch.object(match, 'verify_joint', joint.checked):
        for panel in selected:
            assert not location(panel).exists()
            replies = []
            court.checks = 0
            for case in match.cases(panel, required):
                r = match.evaluate(court, case, models, player, roles)
                replies.append(r)
                if not r['m']['won'] or any(b['reason'] or not b['grades'][0]['win'] for b in r['branches']):
                    match.pilot.summary(r)
            match.store(location(panel), required, panel=panel, rows=replies, checks=court.checks,
                        limits=court.limits.tolist())
            print('saved', panel, len(replies), match.cpu(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(7200)
    campaign(DEV, path, files(), Range, ROLES)
