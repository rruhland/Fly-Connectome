"""CL1362. Practice inside a recorded range, test with and without the projection."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import supported_motor as fit, short_follow as panel
from .short_follow import play,LEVEL,FIRST,ROLES

ROOT = Path('artifacts/cl1362_span_motor')
MODEL = ROOT/'policy.json'
MODES = ('practice','removed')
MODE = MODES[0]


def policy():
    d = json.loads(fit.MODEL.read_text())
    return dict(motor={k:d['fit']['w'] for k in ('one','pair')},w=[0.]*6,bounds=d['bounds'],
                best={k:d['fit']['w'] for k in ('one','pair')},training=d['training'])


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    info = policy()
    assert info==json.loads(MODEL.read_text())
    with (patch.multiple(panel,ROOT=ROOT,MODE=MODE),patch.object(panel.prior,'MODEL',MODEL),
          panel.setup(g)):
        episode = play.episode
        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,association='initial',span=info['bounds'] if MODE=='practice' else None)
                return engine(header,sample)
            with episode(send,*args) as data:
                yield data
        with patch.multiple(play,SCRIPT='span_motor',episode=wrap):
            yield


if __name__=='__main__':
    if sys.argv[1]=='policy':
        MODEL.write_text(json.dumps(policy(),allow_nan=False)+'\n')
    else:
        slot = int(sys.argv[1])
        MODE = MODES[slot//4]
        path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with setup(slot%4):
            play.generate(slot%4)
