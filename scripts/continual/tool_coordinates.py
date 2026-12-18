"""CL476. Reuse a tool observation for every joint reading and write."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import table_mount as trial
from .table_mount import test

ROOT = Path('artifacts/cl476_tool_coordinates')
ROLES = ('online', 'frozen', 'sign', 'opposite', 'posture')


class Coordinates:
    def __init__(self, role, measured):
        a = measured or 0.
        if role == 'sign':
            a = 3.*np.sign(a)
        if role == 'opposite':
            a = -a
        self.shift = np.eye(5)[4]*np.deg2rad(a)
        bus = test.snapshot.restore(slow=True, frozen=role=='frozen')
        self.limits = bus.limits
        self.player = bus.player
        self.posture = role == 'posture'

    def step(self, x, q):
        p = self.player
        send = p.tick % 2 == 0
        if send:
            reading = test.interface.pulses.sensor.encoder(q)
            self.sample = reading+self.shift
            if not p.tick:
                self.sent = q.copy()
                # The public initial reference belongs to the nominal tool.
                # Use it for the original center and axis even on a new tool.
                p.begin(reading)
        if self.posture:
            p.tick += 1
        else:
            if not p.tick:
                # The first call would otherwise reinitialize on the translated
                # encoder and cancel the correction in the reference.
                assert x is None
                p.model.observe(self.sample, p.ref, p.learn)
                p.model.record(np.zeros(5))
                p.tick += 1
            else:
                p.step(x, self.sample)
        if not send:
            return np.zeros(5)
        u, self.sent = test.interface.constrain(p.ref-self.shift, self.sent, self.limits)
        return u


def build(role, measured):
    return Coordinates(role, measured).step


def run(slot):
    from . import achieved_drop as base
    write = base._write

    def save(path, data):
        for f in (Path(trial.__file__), Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path, data)
    with patch.multiple(trial, ROOT=ROOT, ROLES=ROLES, build=build), patch.object(base, '_write', save):
        trial.run(slot)


if __name__ == '__main__':
    run(int(sys.argv[1]))
