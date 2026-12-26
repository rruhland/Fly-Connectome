"""CL1183. Carry a wider initial visual grip estimate through a full session."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import ready_span as panel,grip_range as fit
from .ready_span import play,desk,camera_carry

ROOT = Path('artifacts/cl1183_range_play')
ROLES = ('range','anchor','passive')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def infer(views,q,k):
    assert k=='learn'
    if len(views)!=3 or min(map(len,views))<3:
        return dict(estimate=0.)
    image = np.array([np.median(v,axis=0) for v in views])[None]
    train,labels = fit.prior.synthesize(fit.poses(q))
    def basis(x):
        return fit.prior.design(x,(1,2))
    weights = fit.pinhole.train(basis(train),labels)
    angle = fit.pinhole.predict(weights,basis(image))[0]
    return dict(estimate=float(np.clip(angle,-8,8)))


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.passive = role=='passive'


@contextmanager
def setup(g):
    with panel.setup(g),patch.object(camera_carry.start,'infer',infer):
        original = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,passive=learner.passive)
                return engine(header,sample)
            with original(send,g,item,last,learner) as out:
                yield out
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='range_play',Calibration=Memory,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
