"""CL1368. Test weak rebound practice and arm updates in full camera play."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import surface_motor as fit, short_follow as panel
from .short_follow import play,LEVEL,FIRST,ROLES,INITIAL,level,weights

ROOT = Path('artifacts/cl1368_surface_feedback')
MODEL = ROOT/'policy.json'
MODES = ('initial','online')
MODE = MODES[0]


def policy():
    d = json.loads(fit.MODEL.read_text())
    motor = {k:d['models']['weak']['w'] for k in ('one','pair')}
    return dict(motor=motor,w=[0.]*6,best=motor,training=d['training'])


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    info = policy()
    assert info==json.loads(MODEL.read_text())
    with (patch.multiple(panel,ROOT=ROOT,MODE=MODE),patch.object(panel.prior,'MODEL',MODEL),
          panel.setup(g),patch.object(play,'SCRIPT','surface_feedback')):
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
