"""CL1288. Interrupt detector output after ordinary activation in closed loop."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import elbow_play as previous
from .elbow_play import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,prior

ROOT = Path('artifacts/cl1288_track_loss')
ROLES = ('ball','face','stall')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def lost(t):
    return .075<=t<.145 or .310<=t<.380


class Dropout:
    def __init__(self,role):
        self.role = role
        self.active = None
        self.log = []

    def filter(self,rows):
        for row, wrist in rows:
            if self.active is None or not lost(row['stamp']-self.active):
                yield row,wrist
                continue
            self.log.append(dict(stamp=row['stamp'],ball=bool(row['ball']),face=bool(row['face'])))
            if self.role!='stall':
                yield dict(row,**{self.role:None}),wrist


@contextmanager
def setup(g):
    with previous.setup(g):
        initial,inner = play.Calibration,play.episode
        class Calibration(initial):
            def __init__(self,k):
                super().__init__('online')
                self.loss = k
        @contextmanager
        def episode(engine,g,item,last,learner):
            outage = Dropout(learner.loss)
            def send(header,sample):
                result = engine(header,sample)
                if sample is not None and outage.active is None and result.get('started'):
                    outage.active = sample['now']
                return result
            with inner(send,g,item,last,learner) as out:
                original = play.sim.play.Images
                class Interrupted(original):
                    def read(self,*args,**kwargs):
                        yield from outage.filter(super().read(*args,**kwargs))
                with patch.object(play.sim.play,'Images',Interrupted):
                    yield out
                out[0].update(interrupted=outage.log,activation=outage.active)
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Calibration,episode=episode):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setup(slot):
        play.generate(slot)
