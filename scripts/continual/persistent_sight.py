"""CL497. Use shared optical memory in real-time deferred joint updates."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import optical_persistence_score as learn
from .optical_persistence_score import motor

ROOT = Path('artifacts/cl497_visual_transfer')
ROLES = ('online','frozen','cold','half')


def filtered(step,stream):
    tick = 0
    def act(x,q):
        nonlocal tick
        if not tick%2:
            x,_ = stream.observe(x)
        tick += 1
        return step(x,q)
    return act


def run(slot):
    from . import achieved_drop as base, impact_readout
    write,build = base._write,motor.study.build
    prior = learn.warm()
    def make(role,*args):
        stream = learn.start(role,prior)
        # The wrapper below is inside Deferred. Its internal odd ticks are
        # the delayed observations, with the same spacing as external writes.
        step = build('online',*args)
        tick = 0
        def act(x,q):
            nonlocal tick
            if tick%2:
                x,_ = stream.observe(x)
            tick += 1
            return step(x,q)
        return act
    def save(path,data):
        for f in (Path(__file__),learn.WARM,Path(learn.__file__),Path(learn.skill.__file__),
                  Path(impact_readout.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path,data)
    with patch.multiple(motor,ROOT=ROOT,ROLES=ROLES),patch.object(
            motor.study,'build',make),patch.object(base,'_write',save):
        motor.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
