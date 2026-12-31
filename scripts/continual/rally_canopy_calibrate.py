"""Practice on CL909. Calibrate encoders, use opposite drives on either side of reach."""
from pathlib import Path
import sys

import numpy as np
from . import rally_canopy_pilot as study, rally_canopy as player
from .rally_canopy_pilot import ROOT, BANK, pins, read
from .rally_rebuild_teacher import BANK as REAR
from .rally_rebuild_score import branch
from . import arrival_clock, high_window_player as old

PLAN = ROOT/'CALIBRATION.md'
LOCK = '1c92b3df4d0d4bfd171b325e0ff7fff6719565fa191ff03df3c6797a994f78c6'
OUT = ROOT/'calibrated.json.gz'
motor = player.motor
PACKET_SCALE = np.array([.22, .24, .25, .25, .22, .55, .8, .8, .22, 1.])


def observe(packet):
    if packet is None or packet[4] >= -.85 or packet[1] <= arrival_clock.PLANE:
        return None
    try:
        seen = arrival_clock.flight(packet)[0]
    except ValueError:
        return None
    return seen, np.r_[seen[:2], packet, seen[2], seen[5]]/PACKET_SCALE


def train(archive):
    samples = []
    for packet, label in zip(*archive):
        sight = observe(packet)
        if sight is not None:
            y, x = sight
            samples.append((x, label-np.r_[y, 0.]))
    return tuple(np.array(b) for b in zip(*samples))


def practice(games, leave=None):
    inputs, labels = [], []
    for i, g in enumerate(games):
        if leave == i:
            continue
        obs = g['points'][0]['obs']
        for earlier, r in zip(g['requests'], g['requests'][1:]):
            t = r['tick']
            credit = next(k for k in range(earlier['tick']+1, t+1) if obs[k][0])
            first = next(k for k in range(credit, t+1) if obs[k][1] is not None and obs[k][1][4] < -.85)
            for k in range(first+4, min(first+7, t)):
                if observe(obs[k][1]) is not None:
                    inputs.append(obs[k][1])
                    labels.append(np.r_[r['choice']['f'], t-k])
                    break
    return train((inputs, labels))


def forecast(model, packet):
    sight = observe(packet)
    if sight is None:
        return None
    y, x = sight
    return np.r_[y, 0.]+old.readout(model[0]-x, model[1])


def compensate(log, fore):
    """Measured tracking errors at each demonstration's intended impact time."""
    history = []
    for r in log['rows']:
        if not r['details']['active']:
            continue
        f = np.asarray(r['m']['f'])
        update = r['details']['update']
        if update is not None:
            k, fresh = update
            if f[0]*fresh[0] > 0. and abs(fresh[0]) >= .055 and motor.code(fore, fresh)[10]-k >= 9.:
                f = np.asarray(fresh)
        z = motor.code(fore, f)
        t = z[10]
        i = int(t)
        for mode in ('lift', 'wide'):
            q = np.array(branch(r, mode)['q'])
            if i+1 >= len(q):
                continue
            v = q[i+1]-q[i]
            e = q[i]+(t-i)*v-z[:5]
            sign = np.array([np.sign(f[0]), 1., 1., 1., np.sign(f[0])])
            history.append(np.r_[e*sign, (v-z[5:10])*sign])
    return np.median(history, axis=0)


def demonstrator(bank, f):
    x, y = bank
    ids = f[0]*x[:, 0] > 0.
    z = old.readout((x[ids]-f)/old.DISTANCE, y[ids, :12], 48)
    z[10] += 60.*f[2]
    return z


def steer(z, start, previous, limits, correction, n):
    """Move the start of the terminal motion to give the shoulder time to brake."""
    step, lo, hi = limits
    sign = np.array([np.sign(z[0]), 1., 1., 1., np.sign(z[0])])
    t = z[10]
    duration = min(6., max(t-5., 4.))
    goal = z[:5]-.84*sign*correction[:5]
    end = z[5:10]-.58*sign*correction[5:]
    initial = previous*step
    v = (goal-start-duration*end-1.5*initial)/max(t-duration-1.5, 2.)
    k = np.arange(n+1)
    a = motor.ramp(k, 3.)
    b = motor.ramp(k-t+duration+2., 4.)
    c = motor.ramp(k-t-1., 4.)
    path = start+(k-a)[:, None]*initial+(a-b)[:, None]*v+(b-c)[:, None]*end
    return np.clip(np.diff(np.clip(path, lo, hi), axis=0)/step, -.8, .8)


class Shared(player.Lift):
    def __init__(self, ready, start, last, limits, forecast, bank, hint, wide):
        fore, rear, self.correction, self.variant = bank
        super().__init__(ready, start, last, limits, forecast, rear, hint)
        self.fore = fore
        self.forward = False
        self.taken = None
        side = np.clip(hint[0]/.15, -1., 1.)
        self.stance = self.ready+np.array([.19*side, .84, .2, -.65, .34*side])
        if wide:
            self.stance += [.19*side, .19, .1, -.18, .14*side]

    def approach(self, f, lead, start, previous, n):
        z = motor.code(self.fore if self.forward else self.bank, f)
        z[10] += lead
        if self.forward and self.variant != 'raw':
            return steer(z, start, previous, self.limits, self.correction, n)
        return motor.steer(z, start, self.limits, previous=previous, n=n)

    def choose(self, f):
        if self.variant == 'rear':
            return False
        front = demonstrator(self.fore, f)
        rear = demonstrator(self.bank, f)
        return bool(rear[11] > .03 and front[11] < rear[11]+.01)

    def write(self, receipt, packet):
        k = self.t
        self.t += 1
        if receipt and self.credit is None:
            self.credit = k
        if self.credit is not None and self.first is None and packet is not None and packet[4] < -.85:
            self.first = k
            if k-self.credit < 16 or packet[2] < 1.10:
                self.stance = self.ready
        if self.first is not None and self.first+4 <= k <= self.first+6 and self.taken is None:
            self.predicted = forecast(self.forecast, packet)
            if self.predicted is not None:
                self.taken = k
                self.packet = packet
                x, h = self.predicted[:2]
                if h > 1.20 and abs(x) > .055:
                    self.forward = self.choose(self.predicted[:6])
                    self.proposal = self.approach(self.predicted[:6], max(4., self.predicted[6]),
                                                  self.ref, self.last, 46)
        step, lo, hi = self.limits
        if self.proposal is not None and k-self.taken < len(self.proposal):
            action = self.proposal[k-self.taken]
        elif self.first is not None and (self.taken is not None or k >= self.first+6):
            action = np.clip((self.ready-self.ref)/step, -.49, .49)
        else:
            interval = max(3, 42-k)
            action = np.clip((self.stance-self.ref)/(interval*step), -.40, .40)
            action = self.last+np.clip(action-self.last, -.21, .21)
        self.last = np.clip(action, -.8, .8)
        self.ref = np.clip(self.ref+step*self.last, lo, hi)
        return self.last

    def cue(self, f):
        return bool(self.proposal is not None and f[0]*np.sign(self.predicted[0]) > .04 and f[1] > 1.18)

    def stroke(self, f, ordinary, active, update=None):
        if not active:
            return motor.rejoin(ordinary, self.ref-self.ready, f, self.limits)
        tape = self.approach(f, 0, self.ref, self.last, 46)
        if update is None:
            return tape
        k, fresh = update
        if fresh[0]*f[0] <= 0 or abs(fresh[0]) < .055 or fresh[1] < 1.20:
            return tape
        z = motor.code(self.fore if self.forward else self.bank, fresh)
        if z[10]-k < 10.:
            return tape
        current = self.ref+self.limits[0]*tape[:k].sum(axis=0)
        tape[k:] = self.approach(fresh, -k, current, tape[k-1], len(tape)-k)
        return tape


def parameters():
    with np.load(BANK) as b:
        fore = b['keys'], b['values']
    with np.load(REAR) as b:
        rear = b['keys'], b['codes']
    correction = compensate(read(study.OUT), fore)
    return fore, rear, correction


def pilot(model, kind=Shared, modes=('joint', 'wide', 'raw', 'rear')):
    games = read(study.PRACTICE)['games']
    def plans(m, p, img, limits, params, bank, ready, base):
        nonlocal incoming
        if m['j'] == 1:
            incoming = practice(games, m['i'] if m['panel'] == 909 else None)
        hint = player.predict(params[1]['rgb'], img, True)
        tapes, details = dict(base=base), dict(lens=hint.tolist() if hint is not None else None)
        for name in modes:
            tapes[name] = base
            if hint is not None and hint[1] > 1.16:
                tapes[name], _, record = player.actions(p, img, limits, incoming, (*bank, name), ready,
                                                         np.asarray(m['f']), base[-46:], hint,
                                                         name == 'wide', kind)
                details[name] = record
        return tapes, details
    incoming = None
    return plans


def check(row):
    for name in row['index']:
        if name != 'base':
            study.verify(row, name, row['details'].get(name, {}).get('update'))


def files():
    return {Path(__file__), study.OUT, REAR, Path(arrival_clock.__file__), Path(branch.__code__.co_filename)}


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    assert pins([PLAN])[str(PLAN)] == LOCK
    bank = parameters()
    print(bank[-1])
    study.execute(909, OUT, PLAN, bank, files(), pilot(bank), check)
