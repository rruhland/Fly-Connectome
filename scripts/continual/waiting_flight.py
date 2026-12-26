"""CL1637. Active feedback while deferring the first write one exchange."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import position_play as active
from .position_play import job, varied, fit

ROOT = Path('artifacts/cl1637_waiting_flight')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('warm','cold')


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def condition(g,mode,receipts):
    with active.config('mixed') as clock, job.condition(g,clock,'instant',receipts) as src:
        episode = src.play.episode
        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,waitMode=mode)
                return engine(header,sample)
            with episode(send,*args) as row:
                yield row
        with patch.multiple(src.play,episode=wrap,path=lambda i:path(i,mode),SCRIPT=JS.stem):
            yield src


def generate(g,mode):
    target = path(g,mode)
    assert not target.exists() and mode in MODES
    files = [ROOT/'PROTOCOL.md',Path(__file__),JS,job.JS,active.path(g,'mixed','base'),
             job.law.response.PRIOR,*(JS.with_name(k+'.cjs') for k in
             ('position_response','exposure_motor','flight_direction','renew_motion','elbow_actuator')),
             *(Path(m.__file__) for m in (job,job.host,job.camera,job.base,varied,active))]
    receipts = []
    with condition(g,mode,receipts) as src:
        src.play.generate(g)
        assert len(receipts)==len(job.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files+[target]),receipts=receipts),f,allow_nan=False)
        f.write('\n')
    print(g,mode,job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
