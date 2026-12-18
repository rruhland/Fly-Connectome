"""CL494. Process delayed optics at the next actual position exchange."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import deadline_view as fallback
from .deadline_view import study,ROLES

ROOT = Path('artifacts/cl494_deferred_read')


class Deferred:
    def __init__(self, step):
        self.motor = step
        self.tick = 0
        self.previous = None

    def step(self, x, q):
        t = self.tick
        self.tick += 1
        if t%2:
            if x is not None:
                raise ValueError('Unexpected odd-tick frame')
            return np.zeros(5)
        if t:
            idle = self.motor(x, self.previous)
            if idle.any():
                raise ValueError('Intermediate state cannot issue an action')
        elif x is not None:
            raise ValueError('Observation preceding the first exposure')
        self.previous = q.copy()
        return self.motor(None,q)


def run(slot):
    from . import achieved_drop as base
    write,make = base._write,study.build
    case = study.Changed if slot else study.sim.design.Case
    environment = case.condition
    def lag(self):
        config,offset = environment(self)
        assert offset==1
        return config,2
    def build(*args):
        return Deferred(make(*args)).step
    def save(path,data):
        for f in (Path(__file__),Path(fallback.__file__),Path(study.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path,data)
    with patch.multiple(study,ROOT=ROOT,ROLES=ROLES,build=build),patch.object(
            base,'_write',save),patch.object(case,'condition',lag):
        study.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
