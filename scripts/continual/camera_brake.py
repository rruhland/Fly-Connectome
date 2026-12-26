"""CL1613. Active simulation of vision-limited command protection."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import position_play as active
from .position_play import job, varied, desk, fit

ROOT = Path('artifacts/cl1613_camera_brake')
JS = Path(__file__).with_suffix('.cjs')
PANELS = ('mixed','inward')


def path(g,panel):
    return ROOT/f'{panel}-{g}.json.gz'


def generate(g,panel):
    target = path(g,panel)
    assert not target.exists() and panel in PANELS
    files = [ROOT/'PROTOCOL.md',Path(__file__),JS,job.JS,active.path(g,panel,'base'),
         job.JS.with_name('position_response.cjs'),job.law.response.PRIOR,
         *(Path(m.__file__) for m in (job,job.host,job.camera,job.base,varied,desk,active))]
    receipts = []
    with (active.config(panel) as clock,job.condition(g,clock,'instant',receipts) as src,
          patch.multiple(src.play,path=lambda _:target,SCRIPT=JS.stem)):
        src.play.generate(g)
        assert len(receipts)==len(job.OFFERS)
    with (ROOT/f'cost-{panel}-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files+[target]),receipts=receipts),f,allow_nan=False)
        f.write('\n')
    print(g,panel,job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
