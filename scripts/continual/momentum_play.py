"""CL1319. Causal feedback following the earliest measured flight."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import sliding_switch as prior,momentum
from .sliding_switch import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROOT = Path('artifacts/cl1319_momentum_play')
ROLES = ('online',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    learned = json.loads(momentum.WEIGHTS.read_text())['folds'][g//2]
    assert not any((s-FIRST)//18==g//2 for s in learned['training'])
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,momentum=learned['weights'])
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='momentum_play',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
