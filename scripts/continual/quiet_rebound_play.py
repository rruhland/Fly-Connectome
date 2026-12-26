"""CL1132. Store a passive lesson only after an entirely inactive offer."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import changed_ball as old,quiet_rebound as model,arc_axis
from .changed_ball import play,desk,offers

ROOT = Path('artifacts/cl1132_quiet_rebound')
ROLES = ('observe',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def episode(engine,g,item,last,learner):
    camera = play.sim.motor.shaft_view
    captures,issued = [],[]
    active = False
    class Side(camera.Shaft):
        def __init__(self):
            super().__init__()
            self.marks = []
            captures.append(self.marks)

        def observe(self,mark,packet):
            super().observe(mark,packet)
            self.marks.append(mark)
    def send(header,sample):
        nonlocal active
        t = engine(header,sample)
        if sample is not None:
            active |= bool(t['started'] or sample['allowed'])
            issued.append(t['issued'])
        return t
    with patch.object(camera,'Shaft',Side),old.episode(send,g,item,last,learner) as result:
        yield result
    if not active:
        assert len(issued)==75 and len(captures)==1
        receipt = model.estimate(captures[0],issued,result[0]['prefix']['origin'],arc_axis.prior())
        if receipt is not None:
            learner.response_law.observe(receipt['ratio'])


@contextmanager
def setup(g):
    with old.setup(g):
        create = play.Calibration
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=lambda role:create('recall'),episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
