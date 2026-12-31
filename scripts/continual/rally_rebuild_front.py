"""CL1964. Use a public opponent view to start a common shoulder approach."""
import numpy as np
from . import rival_rgb_fit as lens
from . import rally_rebuild as motor


def camera_key(ball, blade, use_images=True):
    if len(ball) < 5 or len(blade) < 5:
        raise ValueError('insufficient history')
    return lens.basis(ball[:5], blade[:5], use_images=use_images)


def practice(images, use_images):
    table = [r for g in images for r in g['rows']]
    samples = [(camera_key(r['ball'], r['blade'], use_images), r['label']) for r in table]
    x, y = zip(*[(a, b) for a, b in samples if a is not None])
    return lens.fit(x, y)


class Early(motor.Incoming):
    def __init__(self, initial, limits, forecast, bank, speed, estimate):
        super().__init__(initial, limits, forecast, bank)
        self.allowed = estimate is not None and estimate[1] > 1.16
        self.speed = speed

    def write(self, packet):
        k = self.t
        self.t += 1
        if self.first is None and packet is not None and packet[4] < -.85:
            self.first = k
            if self.first < 16 or packet[2] < 1.10:
                self.allowed = False
        if self.first is not None and k == self.first+3 and packet is not None:
            self.packet = packet
            self.predicted = self.forecast.read(packet)
            x, h = self.predicted[:2]
            if self.allowed and abs(x) > .05 and h > 1.20:
                z = motor.code(self.bank, self.predicted[:6])
                z[10] += max(4., self.predicted[6])
                self.proposal = motor.steer(z, self.ref, self.limits, previous=self.last)
        step, lo, hi = self.limits
        if self.proposal is not None and k-self.first-3 < len(self.proposal):
            action = self.proposal[k-self.first-3]
        elif self.allowed and (self.first is None or k < self.first+3):
            action = np.zeros(5)
            action[1] = min(self.speed*min(1., (k+.5)/2.),
                            max(0., self.ready[1]+.95-self.ref[1]))/step[1]
        else:
            action = np.clip((self.ready-self.ref)/step, -.45, .45)
        self.last = np.clip(action, -.8, .8)
        self.ref = np.clip(self.ref+step*self.last, lo, hi)
        return self.last

    def cue(self, f):
        return bool(self.proposal is not None and f[0]*np.sign(self.predicted[0]) > .025 and f[1] > 1.19)
