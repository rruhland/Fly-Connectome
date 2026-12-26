"""CL1322. Remove only the incomplete-flight lateral update."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import landing_bias as panel, sliding_switch as baseline
from .sliding_switch import play,player,desk,camera_carry,changing_clock,LEVEL,level,INITIAL,weights

ROOT = Path('artifacts/cl1322_incomplete_flight')
ROLES = ('masked',)


def select(k):
    global study,FIRST,HEIGHTS,folder,source
    study = (baseline,panel)[k]
    FIRST,HEIGHTS = study.FIRST,study.HEIGHTS
    folder = ROOT/('changing','persistent')[k]
    source = ('online','nearest')[k]


def path(g):
    return folder/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with study.setup(g):
        original = play.throw.learn
        complete = False

        def observe(detections,slope):
            nonlocal complete
            complete = panel.lens.sim_landmarks(detections) is not None
            return original(detections,slope)

        class Memory(play.Calibration):
            def __init__(self,name):
                super().__init__(source)

            def update(self,x,cue,outcome,origin):
                if not complete:
                    outcome = dict(outcome,adjusted=None)
                super().update(x,cue,outcome,origin)

        with (patch.multiple(play,ROOT=folder,ROLES=ROLES,Calibration=Memory),
              patch.object(play.throw,'learn',observe)):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    select(slot//4)
    folder.mkdir(exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
