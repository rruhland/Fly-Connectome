"""CL1295. Closed-loop deployment of held-out short-flight velocity weights."""
from contextlib import contextmanager
import json
import sys
from unittest.mock import patch
from . import sliding_drop as prior, sliding_fit as fit
from .sliding_drop import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST
from .sliding_fit import ROOT

ROLES = ('online',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    weight = json.loads(fit.BANK.read_text())['folds'][g//2]
    assert all((s-FIRST)//18!=g//2 for s in weight['training'])
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,weightsShort=weight['w'])
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,episode=episode,SCRIPT='sliding_skill'):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
