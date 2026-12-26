"""CL1308. A camera lesson on paddle vibration after each ordinary movement."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import relative_flex as model,fitted_play as fit,sliding_switch as prior
from .sliding_switch import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROOT = Path('artifacts/cl1308_flex_play')
ROLES = ('online','locked')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def teach(blade,ticks,frames):
    age = model.latent_age(ticks,frames,blade.model())
    return dict(age=age,accepted=blade.learn(ticks,frames,age,False))


@contextmanager
def setup(g):
    with prior.setup(g):
        initial = play.Calibration
        class Calibration(initial):
            def __init__(self,k):
                super().__init__('online')
                self.adapt_blade = k=='online'

            def calibrate(self,q,frames):
                super().calibrate(q,frames)
                b = fit.learn.Blade()
                assert b.update([a[1:4] for a in q],frames,self.age)
                self.blade = model.Flex(b.weights())
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            ticks,frames = [],[]
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,displacement=fit.filter_for(learner.blade.model()))
                out = engine(header,sample)
                if sample is not None:
                    t = sample['now']
                    ticks.append([t,out['encoder'],out['started']])
                    frames.extend([stamp,t,b,None] for stamp,b in sample['frames'] if b)
                return out
            with inner(send,g,item,last,learner) as out:
                out[0].update(blade_fit=list(map(list,learner.blade.model())))
                yield out
                assert len(ticks)==75 and frames
                if learner.adapt_blade:
                    out[0]['vibration'] = teach(learner.blade,ticks,frames)
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Calibration,SCRIPT='flex_play',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
