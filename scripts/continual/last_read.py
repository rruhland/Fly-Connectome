"""CL1291. Reacquire on a genuine returning observation only on an expiring read."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import reacquire_play as recovery
from .reacquire_play import previous,play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,prior

ROOT = Path('artifacts/cl1291_last_read')
MODES = dict(save='ball',startup='ball',both='stall',ordinary='clean')
ROLES = tuple(MODES)


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Eye(recovery.Reacquire):
    def observe(self,view,wrist):
        if self.accepted and view['final'] and view['now']-self.accepted[0]>.120:
            return super().observe(view,wrist)
        return super().observe(dict(view,paired=False),wrist)


@contextmanager
def setup(g):
    with (patch.object(recovery,'MODES',MODES),patch.object(recovery,'Reacquire',Eye),recovery.setup(g)):
        original,initial = play.episode,play.Calibration
        class Calibration(initial):
            def __init__(self,k):
                super().__init__(k)
                if k=='startup':
                    self.method = 'startup'
        @contextmanager
        def episode(engine,g,item,last,learner):
            with original(engine,g,item,last,learner) as out:
                class Delivered(play.sim.play.Images):
                    def read(self,now,*args,**kwargs):
                        batch = list(super().read(now,*args,**kwargs))
                        for j,(row,wrist) in enumerate(batch):
                            yield dict(row,now=now,final=j==len(batch)-1),wrist
                with patch.object(play.sim.play,'Images',Delivered):
                    yield out
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,episode=episode,Calibration=Calibration):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setup(slot):
        play.generate(slot)
