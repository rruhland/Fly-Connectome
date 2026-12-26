"""CL1232. Combine distinct motor skills using optical evidence."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import movement_field as prior,motion_lessons_score as training
from .movement_field import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1232_response_blend')
BANK = ROOT/'optics.json'
ROLES = ('adapt','fresh','equal')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def fit():
    ratios = {k:[] for k in training.ROLES}
    for g in range(4):
        for r in training.sim.play.read(training.run.path(g)):
            v = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
            if v is not None:
                ratios[r['role']].append(v)
    samples = list(ratios.values())
    mu = [float(np.mean(v)) for v in samples]
    n = [len(v) for v in samples]
    variance = sum(float(np.sum((np.array(v)-m)**2)) for v,m in zip(samples,mu))/(sum(n)-2)
    assert mu[0]<mu[1] and variance>0
    return dict(n=n,mu=mu,variance=variance)


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('recent')
        self.blend = role


@contextmanager
def setup(g):
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,blend=learner.blend)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='response_blend',episode=episode):
            yield


if __name__=='__main__':
    if sys.argv[1]=='fit':
        data = json.dumps(fit(),allow_nan=False)+'\n'
        if BANK.exists():
            assert BANK.read_text()==data
        else:
            BANK.write_text(data)
        print(data)
    else:
        g = int(sys.argv[1])
        with setup(g):
            play.generate(g)
