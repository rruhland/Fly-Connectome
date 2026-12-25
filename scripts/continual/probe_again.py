"""CL1008. Recalibrate during every supervised clearing, keeping body history."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import camera_carry as source
from .camera_carry import play,start

ROOT = Path('artifacts/cl1008_probe_again')
ROLES = ('probe',)
SCRIPT = 'probe_again'


class Measure:
    def __init__(self,k):
        assert k=='probe'

    def read(self,x):
        return start.infer(x['views'],x['q'],'learn')

    def update(self,*args):
        pass


@contextmanager
def episode(engine,g,item,last,learner):
    commands,stops = source.calibration()
    q,warm = [],[]
    transfer = play.transfer
    def observe(header,sample):
        if header and header.get('pause'):
            out = engine(dict(header,again=last is not None,commands=commands.tolist()),sample)
            warm.extend(out['warm'])
            assert len(warm)==len(commands)+(30 if last is not None else 0)
            q.extend(warm[i-len(commands)-1]['encoder'] for i in stops)
            return out
        return engine(header,sample)
    def carry(old,new,at):
        if old is not last:
            return transfer(old,new,at)
        assert at==-55/30
        transfer(old,new,(-55-len(warm))/30)
        for j,t in enumerate(warm,-55-len(warm)):
            new.advance(j,t['steps'])
        assert new.times[-1]==at
    def images(w,sensor,seed):
        return dict(wrist=source.WRIST(w,sensor,seed),q=q,views=start.images(w,sensor,seed,stops))
    with patch.multiple(play,transfer=carry,warmup=lambda _:commands.tolist(),empty_observation=images):
        with source.ORIGINAL(observe,g,item,last,learner) as out:
            yield out


def study():
    return patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT=SCRIPT,offers=source.offers,
                          Calibration=Measure,episode=episode)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
