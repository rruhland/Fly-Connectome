"""CL481. Separate delayed teaching on issued writes from live motor intent."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tool_identity as job

ROOT = Path('artifacts/cl481_bus_credit')
ROLES = ('spread', 'literal', 'midpoint')


class Replay:
    def __init__(self, role, angle):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.driver = job.motor.Coordinates('frozen', angle)
        self.teacher = deepcopy(self.driver.player.model)
        self.previous = None

    def teach(self, q, ref):
        t = self.teacher
        if self.previous is not None:
            before, start, change = self.previous
            middle = before if self.role=='literal' else .5*(before+q)
            first = change*.5 if self.role=='spread' else change
            t.record(first)
            t.observe(middle, start+first*t.stride, True)
            t.record(change-first)
        t.observe(q, ref, True)
        # Only fitted coefficients are shared. Observation and reference state
        # belong to separate histories, with different sample clocks.
        m = self.driver.player.model
        m.gram, m.target, m.n = t.gram, t.target, t.n

    def step(self, x, q):
        d = self.driver
        if d.player.tick%2:
            return d.step(x, q)
        enc = job.test.interface.pulses.sensor.encoder(q)+d.shift
        ref = (q if d.player.tick==0 else d.sent)+d.shift
        self.teach(enc, ref)
        u = d.step(x, q)
        self.previous = enc, ref, u.copy()
        return u


def build(role, last, visual):
    return Replay(role, job.combine(last, visual)[0]).step


def run(slot):
    from . import achieved_drop as base
    write = base._write
    def save(path, data):
        for f in (Path(job.__file__), Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path, data)
    with patch.multiple(job, ROOT=ROOT, ROLES=ROLES, build=build), patch.object(base, '_write', save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
