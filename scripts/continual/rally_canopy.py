"""CL1969 practice. Early camera lift into a direct five-joint drive."""
import numpy as np

from .rally_rebuild_front import camera_key, lens, motor


def ready_posture(games):
    arm = [g['points'][0]['obs'][r['tick']][3][:5]
           for g in games for r in g['requests'][1:]]
    return np.median(arm, axis=0)


def predict(model, image, rgb):
    key = camera_key(image['ball'][:5], image['blade'][:5], rgb)
    return lens.predict(model, key) if key is not None else None


class Lift(motor.Incoming):
    def __init__(self, ready, start, last, limits, forecast, bank, hint, wide=False):
        super().__init__(ready, limits, forecast, bank)
        self.ref = np.asarray(start)
        self.last = np.asarray(last)
        self.credit = None
        side = np.clip(hint[0]/.13, -1., 1.)
        self.stance = self.ready+np.array([.55*side, .94, .26, -.54, .32*side])
        if wide:
            self.stance += [.22*side, .22, .15, -.18, .15*side]

    def write(self, receipt, packet):
        k = self.t
        self.t += 1
        if receipt and self.credit is None:
            self.credit = k
        if self.credit is not None and self.first is None and packet is not None and packet[4] < -.85:
            self.first = k
            if k-self.credit < 16 or packet[2] < 1.10:
                self.stance = self.ready
        if self.first is not None and k == self.first+3 and packet is not None:
            self.packet = packet
            self.predicted = self.forecast.read(packet)
            x, h = self.predicted[:2]
            if h > 1.19 and abs(x) > .035:
                z = motor.code(self.bank, self.predicted[:6])
                z[10] += max(4., self.predicted[6])
                self.proposal = motor.steer(z, self.ref, self.limits, previous=self.last)
        step, lo, hi = self.limits
        if self.proposal is not None and k-self.first-3 < len(self.proposal):
            action = self.proposal[k-self.first-3]
        elif self.first is not None and k >= self.first+3:
            action = np.clip((self.ready-self.ref)/step, -.49, .49)
        else:
            interval = max(3, 42-k)
            action = np.clip((self.stance-self.ref)/(interval*step), -.40, .40)
            action = self.last+np.clip(action-self.last, -.21, .21)
        self.last = np.clip(action, -.8, .8)
        self.ref = np.clip(self.ref+step*self.last, lo, hi)
        return self.last

    def cue(self, f):
        return bool(self.proposal is not None and f[0]*np.sign(self.predicted[0]) > .015 and f[1] > 1.18)


def actions(p, img, limits, forecast, bank, ready, f, ordinary, hint, wide=False, kind=Lift):
    initial = img['start']
    t = img['end']
    a = initial+4
    first = np.array(p['actions'][initial:a])[:, :5]
    obs = p['obs']
    assert obs[a][3][:5] is not None
    arm = kind(ready, obs[a][3][:5], first[-1], limits, forecast, bank, hint, wide)
    prefix = np.array([arm.write(o[0], o[1]) for o in obs[a:t]])
    active = arm.cue(f)
    update = motor.renewed(o[1] for o in obs[t:t+40]) if active else None
    no_revision = arm.stroke(f, ordinary, active)
    last = arm.stroke(f, ordinary, active, update)
    if update:
        np.testing.assert_array_equal(last[:update[0]], no_revision[:update[0]])
    record = dict(active=active, cue=arm.ref.tolist(), first=arm.first, credit=arm.credit,
                  incoming=arm.predicted.tolist() if arm.predicted is not None else None,
                  update=[update[0], update[1].tolist()] if update is not None else None)
    return np.vstack([first, prefix, last]), np.vstack([first, prefix, no_revision]), record
