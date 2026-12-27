"""CL1648. Full image feedback for two policies during the approach."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import camera_brake as cap
from .camera_brake import job,active,fit

ROOT = Path('artifacts/cl1648_opening_effort')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('ease','approach')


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
                    header = dict(header,effort=mode)
                return engine(header,sample)
            with episode(send,*args) as row:
                yield row
        with patch.multiple(src.play,SCRIPT=JS.stem,path=lambda i:path(i,mode),episode=wrap):
            yield src


def generate(g,mode):
    target = path(g,mode)
    assert not target.exists() and mode in MODES
    files = [ROOT/'PROTOCOL.md',Path(__file__),JS,job.JS,cap.JS,cap.path(g,'mixed'),job.law.response.PRIOR,
             *(JS.with_name(k+'.cjs') for k in ('position_response','renew_motion','lift_choice',
                'exposure_motor','elbow_actuator','next_flight','execution_memory')),
             *(Path(m.__file__) for m in (job,job.host,job.camera,job.base,active.varied,active,cap))]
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
