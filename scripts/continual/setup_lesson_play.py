"""CL1514. Simulation-only, periodic host stamps with distinct exposure clocks."""
from contextlib import contextmanager
import json
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
from time import process_time
from unittest.mock import patch

from .setup_lesson_score import ROOT, read


def cpu():
    children = getrusage(RUSAGE_CHILDREN)
    return process_time()+children.ru_utime+children.ru_stime


class Cadence:
    """Produce 32/48 ms host intervals via the historical two-value selector."""

    def __init__(self, phase):
        self.phase = phase % 25
        self.index = 0

    def residual(self, index):
        return ((self.phase + 2*index) % 25 - 12) * .016/25

    def random(self):
        step = (self.phase + 2*self.index) % 25
        self.index += 1
        return 0.0 if step >= 23 else .5


@contextmanager
def schedule(host, mode, receipts):
    class Periodic(host.Images):
        def __init__(self, rig, sensor, seed, model):
            super().__init__(rig, sensor, seed, model)
            cadence = self.draws[0] = Cadence(seed)
            side = self.streams[0]
            original = side.image
            receipt = []
            receipts.append(receipt)

            def image(stamp, sample):
                delta = cadence.residual(side.index) if mode == 'uniform' else 0.
                times = list(map(float, sensor.exposure(stamp + delta)))
                assert max(times) <= stamp
                receipt.append([stamp, delta, min(times), max(times)])
                return original(stamp + delta, sample)
            side.image = image

    with patch.object(host, 'Images', Periodic):
        yield


def path(g, mode):
    return ROOT/f'active-{g}-{mode}.json.gz'


def generate():
    from . import host_delivery as host, renew_motion as base
    costs = []
    for g in range(4):
        if costs and cpu()+1.2*max(costs)>160:
            break
        start = cpu()
        receipts = {}
        pins = {}
        for file in (ROOT/'ACTIVE.md',Path(__file__),Path(base.__file__),Path(host.__file__),
                     Path('scripts/continual/desk_cameras.py'),Path('scripts/continual/separation.py'),
                     Path('scripts/continual/renew_motion.cjs')):
            read(file,pins)
        for mode in ('locked','uniform'):
            target = path(g, mode)
            if target.exists():
                raise FileExistsError(target)
            receipts[mode] = []
            with base.condition('cl1420','vision') as run, run.setup(g):
                roster = list(run.play.offers(g))
                with (patch.object(run.play,'offers',lambda _: [roster[j] for j in (0,1,8)]),
                      patch.object(run.play,'path',lambda _:target),
                      schedule(host, mode, receipts[mode])):
                    run.play.generate(g)
            read(target, pins)
            print('finished', g, mode, cpu(), flush=True)
        costs.append(cpu()-start)
        with (ROOT/f'active-{g}.json').open('x') as f:
            json.dump(dict(receipts=receipts, pins=pins, costs=costs, cpu=cpu()), f)
            f.write('\n')


if __name__ == '__main__':
    generate()
