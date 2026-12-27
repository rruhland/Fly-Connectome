"""CL1715. Bring CL1711 prediction-based assignment into the coupled actor."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import plant_switch as base
from .plant_switch import curves,src,gap

ROOT = Path('artifacts/cl1715_routed_play')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('route','recent','blind')


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


def packet(initial):
    ref = initial['idle'][-1]['issued'][1:4]
    return [(r['encoder'][1:4],np.subtract(r['issued'][1:4],ref).tolist())
            for r in initial['prefix']['prep']]


@contextmanager
def condition(g,mode,receipts,log=None):
    assert mode in MODES
    with patch.dict(os.environ,CL1715_ROLE=mode),base.condition(g,'prior',receipts,log) as sim:
        episode = sim.play.episode
        @contextmanager
        def wrap(engine,*args):
            pending = None
            def send(header,obs):
                nonlocal pending
                if obs is not None and pending is not None:
                    obs = dict(obs,prepared=pending)
                    pending = None
                return engine(header,obs)
            with episode(send,*args) as data:
                pending = packet(data[0])
                yield data
                assert pending is None
        with patch.multiple(sim.play,SCRIPT=JS.stem,path=lambda _:path(g,mode),episode=wrap):
            yield sim


def generate(g,mode):
    assert mode in MODES and not path(g,mode).exists()
    files = base.sources()+[JS,Path(__file__),ROOT/'PROTOCOL.md']
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as sim:
        files.extend(Path(m.__file__) for m in (sim.play,sim.play.job.run))
        sim.play.generate(g)
        assert len(receipts)==len(log)==len(gap.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=gap.job.base.cpu(),pins=src.pins(files+[path(g,mode)]),
                  curves=curves(g),receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,gap.job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
