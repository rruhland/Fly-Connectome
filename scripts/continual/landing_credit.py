"""CL1344. Credit predicted landing error to pitch using completed public flights."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import hand_release as prior, desk_landmarks as lens
from .hand_release import play

ROOT = Path('artifacts/cl1344_landing_credit')
MODES = ('landing','recent')


def correction(marks,slope):
    pair = lens.landmarks(marks)
    if not pair or pair['interval_ms']<=0:
        return None
    dx = next(p.dx for p in marks if p.frame==pair['second_ms'])
    return 500*(dx+pair['drift_r'])/(pair['interval_ms']*slope)


@contextmanager
def variant(name):
    assert name in MODES
    @contextmanager
    def install(g):
        with prior.setup(g):
            learn = play.throw.learn
            offset = None

            def observe(detections,slope):
                nonlocal offset
                offset = correction(lens.sim_marks(detections),slope) if name=='landing' else None
                return learn(detections,slope)

            class Memory(play.Calibration):
                def __init__(self,role):
                    super().__init__(role)
                    self.direct.role = 'recent'

                def update(self,x,cue,lesson,origin):
                    nonlocal offset
                    if offset is not None and lesson['adjusted'] is not None:
                        lesson = dict(lesson,adjusted=offset)
                    offset = None
                    super().update(x,cue,lesson,origin)

            with (patch.object(play,'Calibration',Memory),patch.object(play.throw,'learn',observe)):
                yield
    with patch.object(prior,'ROOT',ROOT/name):
        yield install


if __name__=='__main__':
    slot = int(sys.argv[1])
    with variant(MODES[slot//4]) as install:
        prior.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with install(slot%4):
            play.generate(slot%4)
