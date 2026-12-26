"""CL1540. Retrieve one earlier movement at Ready, then play without further body writes."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import stopping_play as source
from .stopping_play import law, base, CLOCKS

ROOT = Path('artifacts/cl1540_ready_response')
JS = Path(__file__).with_suffix('.cjs')
FIRST = 154001
HEIGHTS = np.random.default_rng(154000).integers(211,259,size=(4,9)).tolist()
OFFERS = (0,1,8)
MODES = ('nearest','pooled','frozen')


def style(g,j):
    if j == 8:
        return 'held'
    return 'gentle' if (g+j)%2 == 0 else 'inward'


def level(g,j):
    return None if j == 8 else (.69 if j == 0 else .62)


def path(g,clock,mode):
    return ROOT/f'{clock}-{mode}-{g}.json.gz'


def donor(g,clock):
    return source.path(g,clock,'guard')


def read(file):
    with gzip.open(file) as f:
        return json.load(f)


def key(trace):
    t = trace[0]
    assert not t['started'] and not t['obs']['allowed']
    u = np.asarray(t['issued'][1:4])
    return (np.r_[u,u-t['encoder']]/law.STEP).tolist()


def movement(trace):
    active = [r for r in trace if r['started']]
    t0 = active[0]['obs']['now']
    q0 = active[0]['encoder']
    u0 = trace[0]['issued'][1:4]
    return [(1000*(r['obs']['now']-t0),tuple(np.subtract(r['issued'][1:4],u0)),
             tuple(np.subtract(r['encoder'],q0))) for r in active]


def bank(traces):
    """One isolated lesson per movement. No labels, contact data or evaluation results."""
    pooled = law.response.Profile()
    frozen = law.active.state(pooled)
    entries = []
    for trace in traces:
        profile = law.response.Profile()
        tape = movement(trace)
        profile.follow(tape)
        pooled.follow(tape)
        entries.append(dict(key=key(trace),body=law.active.state(profile)))
    return dict(entries=entries,pooled=law.active.state(pooled),frozen=frozen)


def memory(clock):
    return bank(read(donor(g,clock))[0]['trace'] for g in range(4))


@contextmanager
def condition(g,clock,mode,receipts,history):
    assert mode in MODES and clock in CLOCKS
    # The historical guard uses the supplied public body throughout each drop.
    # Disable its between-drop updates. Only the key-value bank supplies a new estimate.
    with (patch.multiple(source,FIRST=FIRST,HEIGHTS=HEIGHTS,OFFERS=OFFERS,style=style,level=level),
          source.condition(g,clock,'guard',receipts) as run):
        episode = run.play.episode

        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,memory=dict(history,mode=mode))
                return engine(header,sample)
            with episode(send,*args) as data:
                yield data

        with (patch.object(run,'MODE','frozen'),
              patch.multiple(run.play,episode=wrap,path=lambda _:path(g,clock,mode),SCRIPT=JS.stem)):
            yield run


def generate(g):
    files = [Path(__file__),JS,ROOT/'PROTOCOL.md',Path(source.__file__),source.JS,law.response.PRIOR,
             Path(law.response.__file__),Path(law.active.__file__),Path(law.__file__)]
    receipts = {}
    for clock in CLOCKS:
        files.extend(donor(k,clock) for k in range(4))
        history = memory(clock)
        receipts[clock] = {}
        for mode in MODES:
            file = path(g,clock,mode)
            if file.exists():
                raise FileExistsError(file)
            samples = receipts[clock][mode] = []
            with condition(g,clock,mode,samples,history) as run:
                run.play.generate(g)
            assert len(samples)==len(OFFERS)
            files.append(file)
            print(clock,mode,g,base.cpu(),flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(pins=law.source.pins(files),cpu=base.cpu(),receipts=receipts),f,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    generate(int(sys.argv[1]))
