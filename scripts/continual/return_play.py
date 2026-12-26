"""CL1386. Same development worlds as CL1377. The active path uses public inputs."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import return_drive as drive, rebound_play as source
from .rebound_play import (play,player,desk,camera_carry,changing_clock,INITIAL,weights,ROLES,
        previous,base,Material,FIRST,LEVEL,HEIGHTS,ANGLES,level,spin,offers,adjustment,memory,fit)

ROOT = Path('artifacts/cl1386_return_play')
MODEL = ROOT/'policy.json'
MODES = ('carry','neutral','early')
MODE = MODES[0]


def policy():
    info = source.policy()
    info['transition'] = json.loads(drive.MODEL.read_text())['w']
    return info


def readout(info,mode,prior):
    return dict(w=info['transition'],prior=prior if mode=='carry' else .62,early=mode=='early')


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    info = json.loads(MODEL.read_text())
    assert info==policy()
    with (patch.multiple(previous,ROOT=ROOT,MODE=MODE,FIRST=FIRST,HEIGHTS=HEIGHTS,
                         ANGLES=ANGLES,spin=spin,offers=offers,LEVEL=LEVEL),
          patch.object(previous.prior,'MODEL',MODEL),patch.object(base,'Ball',Material),previous.setup(g)):
        episode = play.episode
        offer = play.sim.motor.offer
        prior = .62

        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,returnMotor=readout(info,MODE,prior))
                if header and header.get('commands'):
                    header = dict(header,association='online')
                return engine(header,sample)
            with episode(send,*args) as data:
                yield data

        def feedback(*args,**kwargs):
            nonlocal prior
            out = offer(*args,**kwargs)
            lesson = memory.observe(out['detections'],[(s['obs']['now'],s['encoder']) for s in out['trace']])
            out.update(material_prior=prior,material_lesson=lesson)
            prior = memory.update(prior,lesson)
            return out
        with (patch.multiple(play,episode=wrap,SCRIPT='return_play'),
              patch.object(play.sim.motor,'offer',feedback)):
            yield


if __name__=='__main__':
    if sys.argv[1]=='policy':
        MODEL.write_text(json.dumps(policy(),allow_nan=False)+'\n')
    else:
        slot = int(sys.argv[1])
        MODE = MODES[slot//4]
        path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with setup(slot%4):
            play.generate(slot%4)
