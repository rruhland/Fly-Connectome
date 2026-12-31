"""CL1951. Candidate preparation online before the public cue."""
import numpy as np

from . import high_window_player as direct


class Forecasts:
    """Calibrate the third subsequent reading against later ordinary cue estimates."""
    def __init__(self, practice, mode='fixed'):
        self.practice = practice
        self.mode = mode
        self.begin()

    def begin(self):
        if self.mode != 'carry' or not hasattr(self, 'examples'):
            self.examples = self.practice

    def predict(self, packet):
        x, y = self.examples
        return direct.readout((x-packet)/direct.CUE, y)

    def observe(self, packet, cue):
        if self.mode in ('carry', 'reset') and packet is not None:
            x, y = self.examples
            self.examples = np.vstack((x, packet)), np.vstack((y, cue))


class Preparation:
    """Bounded approach before the ordinary cue. No future timing input."""
    def __init__(self, ref, limits, forecasts, mode='early'):
        self.initial = np.asarray(ref).copy()
        self.state = self.initial.copy()
        self.step, self.lo, self.hi = limits
        self.forecasts = forecasts
        self.mode = mode
        self.t = 0
        self.first = self.packet = self.estimate = None
        self.sign = 0.

    def write(self, packet):
        t = self.t
        self.t += 1
        if self.first is None and packet is not None and packet[4] < -.85:
            self.first = t
        if self.first is not None and t == self.first+3 and packet is not None:
            self.packet = packet
            self.estimate = self.forecasts.predict(packet)
            x, height = self.estimate[:2]
            if self.first >= 23 and height > 1.22 and abs(x) > .19:
                self.sign = float(np.sign(x))

        if self.sign:
            sign = self.sign
            speed = np.array([.62, .36, .13, .42, .35])
            if self.mode == 'on_read':
                speed[1] = .73
            goal = self.initial+[1.16*sign, 1.24, .38, -.94, .71*sign]
        elif self.mode == 'early' and t >= 16 and (
                self.first is None or self.first >= 16 and t < self.first+3):
            speed = np.full(5, .36)
            goal = self.initial+[0., .47, 0., 0., 0.]
        elif self.mode == 'first' and self.first is not None and (
                self.first >= 23 and t < self.first+3 and packet is not None and packet[2] > 1.25):
            speed = np.full(5, .76)
            goal = self.initial+[0., .47, 0., 0., 0.]
        else:
            speed = np.full(5, .48)
            goal = self.initial
        if self.mode == 'first' and self.sign:
            speed[1] = .73
        rate = np.clip((goal-self.state)/self.step, -speed, speed)
        self.state = np.clip(self.state+self.step*rate, self.lo, self.hi)
        return rate

    def finish(self, cue):
        self.forecasts.observe(self.packet, cue)
        return bool(cue[0]*self.sign > .09 and cue[1] > 1.18)


def prepare(m, p, limits, forecasts, mode):
    credit, t = m['credit'], m['t']
    obs = p['obs']
    actor = Preparation(obs[credit][3][:5], limits, forecasts, mode)
    commands = np.array([actor.write(o[1]) for o in obs[credit:t]])
    active = actor.finish(m['f'])
    return commands, actor, active
