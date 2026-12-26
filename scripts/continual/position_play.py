"""CL1587. Whole active releases and optical feedback after learning position."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import position_motor as fit, desk_span as desk, settle_credit as varied
from .settle_credit import job

ROOT = Path('artifacts/cl1587_position_play')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('carry','fixed','reset')
PANELS = ('mixed','inward')
JOBS = [('mixed',m) for m in MODES]+[('inward','carry')]


def path(g,panel,mode):
    if mode=='base':
        return varied.path(g,'base') if panel=='mixed' else desk.path(g,'locked','instant')
    return ROOT/f'{panel}-{mode}-{g}.json.gz'


@contextmanager
def config(panel):
    if panel=='mixed':
        with patch.multiple(job,FIRST=varied.FIRST,HEIGHTS=varied.HEIGHTS,OFFERS=varied.OFFERS,
                launch=varied.launch,level=varied.level,style=lambda g,j:'held' if j==8 else 'mixed'):
            yield varied.CLOCK
    else:
        assert panel=='inward'
        with desk.config('instant'):
            yield 'locked'


@contextmanager
def play(g,panel,mode,receipts):
    with config(panel) as clock, job.condition(g,clock,'instant',receipts) as src:
        episode = src.play.episode
        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,condition=mode)
                return engine(header,sample)
            with episode(send,*args) as record:
                yield record
        with patch.multiple(src.play,episode=wrap,path=lambda i:path(i,panel,mode),SCRIPT=JS.stem):
            yield src


def generate(g,k):
    panel,mode = JOBS[k]
    model = fit.ROOT/'fit.json'
    record = json.loads(model.read_bytes())
    files = list(map(Path,record['pins']))
    assert fit.src.pins(files)==record['pins']
    target = path(g,panel,mode)
    files += [model,ROOT/'PROTOCOL.md',Path(__file__),JS,job.JS,path(g,panel,'base'),target,
              job.JS.with_name('position_response.cjs'),job.law.response.PRIOR,
              *(Path(m.__file__) for m in (job,job.host,job.camera,varied,desk))]
    assert not target.exists()
    receipts = []
    with play(g,panel,mode,receipts) as src:
        src.play.generate(g)
        assert len(receipts)==len(job.OFFERS)
    with (ROOT/f'cost-{k}-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files),receipts=receipts),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    generate(*map(int,sys.argv[1:]))
