"""CL1639. Active image feedback for the previously practiced pitch motor."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import camera_brake as cap, monotone_drive as train
from .camera_brake import job,active,fit

ROOT = Path('artifacts/cl1639_rate_feedback')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('instant','fixed')


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def condition(g,mode,receipts):
    with active.config('mixed') as clock,job.condition(g,clock,mode,receipts) as src:
        with patch.multiple(src.play,SCRIPT=JS.stem,path=lambda i:path(i,mode)):
            yield src


def generate(g,mode):
    target = path(g,mode)
    assert not target.exists() and mode in MODES
    files = [ROOT/'PROTOCOL.md',Path(__file__),JS,job.JS,active.path(g,'mixed','base'),
             cap.JS,cap.path(g,'mixed'),train.ROOT/'fit.json',job.law.response.PRIOR,
             *(JS.with_name(k+'.cjs') for k in ('position_response','renew_motion',
                'exposure_motor','elbow_actuator','next_flight')),
             *(Path(m.__file__) for m in (job,job.host,job.camera,job.base,active.varied,active,train))]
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
