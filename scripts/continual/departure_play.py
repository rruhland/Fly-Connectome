"""CL1658. Changed pitch control with rendered side and hand images."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import gap_transfer as gap, rate_feedback as carrier
from .departure_motion import ROOT, MODES, src, run, GFILE

JS = Path(__file__).with_name('departure_motion.cjs')


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def condition(g,mode,receipts,log=None):
    observer = mode if mode in ('fixed','reset') else 'carry'
    with gap.condition(g,observer,receipts,log) as sim:
        episode = sim.play.episode
        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause') and mode!='carrier':
                    header = dict(header,direction=dict(blind=0,reverse=-1).get(mode,1))
                return engine(header,sample)
            with episode(send,*args) as result:
                yield result
        with patch.multiple(sim.play,episode=wrap,path=lambda k:path(k,mode),
                            SCRIPT=carrier.JS.stem if mode=='carrier' else JS.stem):
            yield sim


def generate(g,mode):
    assert mode in MODES and not path(g,mode).exists()
    files = [Path(__file__),JS,carrier.JS,gap.job.JS,gap.cap.JS,run.BASE,GFILE,ROOT/'fit.json',
             gap.job.law.response.PRIOR,ROOT/'PROTOCOL.md',gap.ROOT/f'cost-carry-{g}.json',
             *(Path(m.__file__) for m in (gap,gap.job,gap.sim,gap.gap,gap.pair,carrier))]
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as sim:
        sim.play.generate(g)
        assert len(receipts)==len(log)==len(gap.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=gap.job.base.cpu(),pins=src.pins(files+[path(g,mode)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,gap.job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
