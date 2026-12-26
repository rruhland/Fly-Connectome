"""CL1638. Acquire a flight prediction but withhold the first command."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import waiting_flight as previous
from .waiting_flight import fit,job

ROOT = Path('artifacts/cl1638_prepare_flight')
JS = Path(__file__).with_suffix('.cjs')


def path(g):
    return ROOT/f'prepared-{g}.json.gz'


@contextmanager
def condition(g,mode,receipts):
    assert mode=='warm'
    with previous.condition(g,mode,receipts) as src:
        with patch.multiple(src.play,SCRIPT=JS.stem,path=path):
            yield src


def generate(g):
    target = path(g)
    assert not target.exists()
    files = [ROOT/'PROTOCOL.md',Path(__file__),JS,Path(previous.__file__),previous.JS,
             previous.path(g,'warm'),previous.ROOT/f'cost-warm-{g}.json']
    receipts = []
    with condition(g,'warm',receipts) as src:
        src.play.generate(g)
        assert len(receipts)==len(job.OFFERS)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files+[target]),receipts=receipts),f,allow_nan=False)
        f.write('\n')
    print(g,job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]))
