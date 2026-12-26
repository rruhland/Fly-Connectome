"""CL1242. Exclude archived movements used to construct the simulator."""
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
import sys
from unittest.mock import patch

from . import personal_start as old
from .personal_start import prior,play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level,arm

ROOT = Path('artifacts/cl1242_separate_start')
ROLES = ('mean','wrong','startup')
IDS = ('51','52','53','54','55','57','58')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def learned():
    model = arm.Profile()
    used = []
    for key,tape in arm.logs.read(StringIO(arm.logs.recorded())):
        if key in IDS:
            model.follow(tape)
            used.append(key)
    assert tuple(used)==IDS
    return model.save()


@contextmanager
def setup(g):
    with patch.multiple(old,ROOT=ROOT,ROLES=ROLES,learned=learned),old.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands') and learner.personal=='wrong':
                    body = header['response']
                    w = body['mean']
                    header = dict(header,response=dict(body,mean=w[8:]+w[:8]))
                return engine(header,sample)
            with inner(send,g,item,last,learner) as result:
                yield result
        with patch.object(play,'episode',episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
