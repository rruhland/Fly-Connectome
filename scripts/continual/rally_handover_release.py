"""CL1980. A partial withdrawal and an optical correction of steep upward faces."""
from pathlib import Path
import sys
import numpy as np

from . import rally_handover as prior, rally_handover_pilot as pilot
from .rally_handover_source import ROOT, pins

PLAN = ROOT/'REVISION.md'
LOCK = '1c038c4078211b5eadc24463934a26b43dde3cb76460af026062300ed545d494'
OUT = ROOT/'release.json.gz'
ROLES = ('base', 'release', 'no_tilt', 'no_update', 'stronger')


def tilt(z, normal, reference, limits, target):
    """Fit two small angular changes to lower the upward face while preserving lateral direction."""
    sign = np.sign(z[0])
    lift = (normal[0]*np.sin(z[4])+normal[1]*np.cos(z[4]))*np.cos(z[1:4].sum())
    amount = np.clip((lift-target)*1.23, 0., .165)
    z = z.copy()
    z[0] += sign*.64*amount
    z[4] += sign*amount
    z[5] -= sign*.055*amount
    z[10] += .8*amount
    return prior.low.motor.legacy.policy.approach(z, reference, limits, lag=1.5)


class Release(prior.Move):
    normal = None

    def posture(self):
        if self.new and self.credit is not None and self.t-1-self.credit >= 14:
            side = np.clip(self.hint[0]/.15, -1., 1.)
            return self.home+np.array([.22*side, .50, .52, -.22, .15*side])
        return super().posture()

    def sight(self, packet):
        if not self.new:
            return super().sight(packet)
        since = self.first-self.credit
        fast = since <= 14 and packet[2] < 1.12 and packet[1] < 1.2
        sign = int(np.sign(packet[0]+.6*packet[3]))
        if fast and sign == self.side:
            self.direction = sign
            return
        if packet[2] < 1.18:
            if self.skipped:
                value = packet[0]+.55*packet[3]+.35*np.clip(self.hint[0], -.35, .35)
                self.side = int(np.sign(value))
            self.direction = self.side
            self.bridge = True
        elif since >= 16 and packet[1] > .82 and packet[2] > 1.19:
            return super().sight(packet)

    def prepare(self, receipt, packet):
        if not self.new:
            return super().prepare(receipt, packet)
        if (self.bridge and self.tall is None and self.first is not None
                and self.first+4 <= self.t <= self.first+6 and packet):
            fresh = prior.glimpse(packet)
            if fresh is not None and fresh[0][0]*self.side < .075:
                self.direction = 0
        return super().prepare(receipt, packet)

    def low_drive(self, f, pending=False):
        label, old = super().low_drive(f, pending)
        if label != 'wide' or not self.new or self.variant == 'no_tilt':
            return label, old
        z = self.model.wide.read(f, self.ref, *prior.OPTION)
        target = .36 if self.variant == 'stronger' else .415
        return label, tilt(z, self.normal, self.ref, self.limits, target)

    def cue(self, f):
        label = super().cue(f)
        if (not self.new or self.variant == 'no_update' or self.tall is not None
                or label == 'low' or not self.side or self.side*self.ref[0] <= .40 or self.ref[2] <= -.82):
            return label
        age = self.t-self.first if self.first is not None else 0
        if age < 4 or (age <= 5 and (f[1] < .78 or f[2] >= .56)):
            self.trigger = max(1, (4 if age < 4 else 6)-age)
            if self.kind == 'rejoin':
                proxy = self.f.copy()
                proxy[0] = self.side*np.clip(abs(proxy[0]), .10, .40)
                proxy[[1, 2, 5]] = np.clip(proxy[[1, 2, 5]], [.84, .33, -1.1], [1.03, .45, .50])
                self.kind, self.drive = self.low_drive(proxy, pending=True)
        return self.kind

    def command(self, packet, ordinary, q, ref):
        if self.trigger is not None and self.revised is None and self.trigger <= self.k <= self.trigger+2:
            fresh = prior.renew(self.model.revise, packet)
            if fresh is not None and abs(fresh[2]+self.k/60.-self.f[2]) < .045:
                self.trigger = None
        return super().command(packet, ordinary, q, ref)


def files():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert pins([PLAN])[str(PLAN)] == LOCK
    Release.normal = body.Arm().coef[-2:, 1].copy()
    return {Path(__file__), Path(body.__file__), body.MODEL, PLAN, pilot.PILOT}


if __name__ == '__main__':
    sys.setrecursionlimit(6800)
    pilot.run(909, OUT, files(), Release, ROLES)
