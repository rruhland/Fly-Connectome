"""CL1358. Use only measurements received before the current decision."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import residual_motion as fit, short_follow as panel
from .short_follow import play,LEVEL,FIRST,ROLES

ROOT = Path('artifacts/cl1358_coast_play')
MODES = ('online','base','warm')
MODE = MODES[0]


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    response = fit.profile_evidence.Response(json.loads(fit.TABLE.read_text())['broad'])
    weights = json.loads(fit.MODEL.read_text())['w']
    warm = None
    with (patch.multiple(panel,ROOT=ROOT,MODE=MODE),patch.object(panel.prior,'MODEL',fit.base.MODEL),
          panel.setup(g)):
        episode = play.episode
        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                nonlocal warm
                if header and header.get('commands'):
                    header = dict(header,association='initial',residual=weights if MODE!='base' else [0.]*40)
                if sample is not None:
                    kernel = warm if MODE=='warm' else response.w
                    sample = dict(sample,kernel=kernel.reshape(3,8).tolist())
                out = engine(header,sample)
                if header and header.get('pause'):
                    fit.observe(response,out['warm'])
                    if out['warm']:
                        warm = response.w.copy()
                    fit.observe(response,out['idle'])
                elif header:
                    fit.observe(response,out['prep'])
                else:
                    fit.observe(response,[out])
                return out
            with episode(send,*args) as data:
                yield data
        with patch.multiple(play,SCRIPT='coast_play',episode=wrap):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    MODE = MODES[slot//4]
    path(slot%4).parent.mkdir(parents=True,exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
