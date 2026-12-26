"""CL1246. Calibrate a response association before playing each session."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import separate_start as prior,setup_match
from .separate_start import arm,play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level

ROOT = Path('artifacts/cl1246_response_match')
ROLES = ('matched','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def bank():
    table = json.loads(arm.PRIOR.read_text())['broad']
    kernels = setup_match.choices(table['mean'],prior.learned()['mean'])
    return {k:v.ravel().tolist() for k,v in kernels.items()}


@contextmanager
def setup(g):
    weights = bank()
    with (patch.object(play.job.run,'alternate',lambda _:True),
          patch.multiple(prior,ROOT=ROOT,ROLES=ROLES),prior.setup(g)):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            choices = []
            def send(header,sample):
                if header and header.get('commands'):
                    out = engine(dict(header,responses=weights),sample)
                    choices.append(out['choice'])
                    return out
                return engine(header,sample)
            with inner(send,g,item,last,learner) as result:
                if last is None:
                    result[0]['association'], = choices
                else:
                    assert not choices
                yield result
        with patch.multiple(play,episode=episode,SCRIPT='response_match'):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
