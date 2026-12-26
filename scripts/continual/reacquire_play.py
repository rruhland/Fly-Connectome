"""CL1289. Estimate velocity across short gaps using newly measured ball positions."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import track_loss as outage
from .track_loss import previous,play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,prior

ROOT = Path('artifacts/cl1289_reacquire_play')
MODES = dict(returned='ball',resumed='stall',clear='clean')
ROLES = tuple(MODES)
Vision = play.sim.play.desk.Vision


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Reacquire(Vision):
    def __init__(self):
        super().__init__()
        self.accepted = None
        self.updates = []

    def observe(self,view,wrist):
        regular = super().observe(view,wrist)
        if regular:
            self.accepted = self.previous
            return regular
        if (not self.accepted or not self.previous or not wrist or not view.get('paired')
                or not view.get('active')):
            return None
        t,y,z = self.previous
        t0,y0,z0 = self.accepted
        dt = t-t0
        if not .040<=dt<=.120:
            return None
        vy,vz = (y-y0)/dt,(z-z0)/dt
        if vy*vy+vz*vz>16:
            return None
        self.updates.append(dict(stamp=t,previous=t0,vz=vz))
        self.accepted = self.previous
        return dict(y=y,z=z,vy=vy,vz=vz,released=self.released)


@contextmanager
def setup(g):
    with previous.setup(g):
        initial,inner = play.Calibration,play.episode
        class Calibration(initial):
            def __init__(self,k):
                super().__init__('online')
                self.loss = MODES[k]
        @contextmanager
        def episode(engine,g,item,last,learner):
            loss = outage.Dropout(learner.loss)
            def send(header,sample):
                result = engine(header,sample)
                if sample is not None and loss.active is None and result.get('started'):
                    loss.active = sample['now']
                return result
            with inner(send,g,item,last,learner) as out:
                original = play.sim.play.Images
                events = []
                class Eye(Reacquire):
                    def __init__(self):
                        super().__init__()
                        self.updates = events
                class Interrupted(original):
                    def read(self,*args,**kwargs):
                        raw = super().read(*args,**kwargs)
                        if learner.loss!='clean':
                            raw = loss.filter(raw)
                        for row,wrist in raw:
                            paired = bool(wrist and abs(row['stamp']-wrist['stamp'])<=.052)
                            yield dict(row,paired=paired,active=loss.active is not None),wrist
                with (patch.object(play.sim.play,'Images',Interrupted),
                      patch.object(play.sim.play.desk,'Vision',Eye)):
                    yield out
                out[0].update(interrupted=loss.log,activation=loss.active,reacquired=events)
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Calibration,episode=episode):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setup(slot):
        play.generate(slot)
