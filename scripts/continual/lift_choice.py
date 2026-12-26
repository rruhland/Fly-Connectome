"""CL1335. Compare changing and fixed priors for the same learned joint readout."""
from contextlib import contextmanager
import json
import sys
from unittest.mock import patch
from . import sliding_switch as prior
from .lift_choice_fit import ROOT,MODEL
from .sliding_switch import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROLES = ('online',)
MODES = ('online','fixed')
MODE = 'online'


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    policy = json.loads(MODEL.read_text())
    choice = {k:policy[k] for k in ('motor','w')}
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,choice=choice,association=MODE)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT/MODE,ROLES=ROLES,SCRIPT='lift_choice',episode=episode):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    MODE = MODES[slot//4]
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
