"""CL1350. Let a successful flight teach its actual preparation action."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

from . import bounce_value, flight_credit, weak_opening
from .flight_credit import play

ROOT = Path('artifacts/cl1350_hold_success')
MODULES = dict(new=weak_opening.run,long=flight_credit.long,short=flight_credit.short)


def retention(arcs):
    if not all(arcs):
        return 0.
    return min(1.,arcs[0]['rise_mm']/45.)*min(1.,arcs[1]['rise_mm']/20.)


@contextmanager
def study(key,root=ROOT,credit=retention):
    module = MODULES[key]
    base = module.setup

    @contextmanager
    def setup(g):
        with base(g):
            original = play.throw.learn
            weight = None

            def observe(detections,slope):
                nonlocal weight
                weight = credit(bounce_value.read(detections))
                return original(detections,slope)

            class Memory(play.Calibration):
                def update(self,x,cue,lesson,origin):
                    nonlocal weight
                    assert weight is not None
                    before = len(self.direct.entries)
                    super().update(x,cue,lesson,origin)
                    assert len(self.direct.entries)==before+1
                    wrist,corrected = self.direct.entries[-1]
                    if corrected is not None:
                        corrected = (1-weight)*corrected-weight*sum(origin)
                        self.direct.entries[-1] = (wrist,corrected)
                    weight = None

            with (patch.object(play,'Calibration',Memory),patch.object(play.throw,'learn',observe)):
                yield

    context = weak_opening.study() if key=='new' else nullcontext()
    with context,patch.multiple(module,ROOT=root/key,MODE='initial',setup=setup):
        yield module


def generate(slot):
    with study(list(MODULES)[slot//4]) as module:
        module.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with module.setup(slot%4):
            play.generate(slot%4)


if __name__=='__main__':
    generate(int(sys.argv[1]))
