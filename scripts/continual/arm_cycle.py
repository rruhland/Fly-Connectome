"""CL1249. Compare retaining responses through a change and restoration."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import response_match as prior
from .response_match import play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level

ROOT = Path('artifacts/cl1249_arm_cycle')
ROLES = ('fresh','single','startup','recall')
alternate = play.job.run.alternate


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with patch.multiple(prior,ROOT=ROOT,ROLES=ROLES),prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,cycle=learner.personal)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as result:
                yield result
        with patch.object(play.job.run,'alternate',alternate),patch.multiple(play,episode=episode,SCRIPT='arm_cycle'):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
