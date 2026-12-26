"""CL1244. Cross the two simulated joint orders with all four rooms."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import separate_start as prior
from .separate_start import arm,play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level

ROOT = Path('artifacts/cl1244_body_cross')
ROLES = ('mean','wrong','reference')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def alternate(g):
    assert 0<=g<4
    return g%2==0


@contextmanager
def setup(g):
    with (patch.object(play.job.run,'alternate',alternate),
          patch.multiple(prior,ROOT=ROOT,ROLES=ROLES),prior.setup(g)):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    assert header['mechanics']==alternate(g)
                    if learner.personal=='reference':
                        header = dict(header,response=json.loads(arm.PRIOR.read_text())['broad'])
                return engine(header,sample)
            with inner(send,g,item,last,learner) as result:
                yield result
        with patch.object(play,'episode',episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
