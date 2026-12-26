"""CL1325. Compare first measured evidence with inherited activation on CL1296."""
from contextlib import contextmanager
import json
import sys
from unittest.mock import patch
from . import sliding_switch as prior
from .relay_train import ROOT,MODEL
from .sliding_switch import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROLES = ('online',)
MODE = 'current'


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    learned = json.loads(MODEL.read_text())
    assert all(s['seed']>=132101 for s in learned['training'])
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,relay=learned['weights'],association=MODE)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT/MODE,ROLES=ROLES,SCRIPT='relay_lift',episode=episode):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    MODE = ('current','prior')[slot//4]
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
