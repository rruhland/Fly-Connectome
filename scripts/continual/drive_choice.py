"""CL1765. Choose the active feedback law using ordinary preparation only."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import table_observer as source, lift_archive as library
from .table_observer import base, setup, run, train

ROOT = Path('artifacts/cl1765_drive_choice')
FIRST = 176501
JS = Path(__file__).with_suffix('.cjs')
MODES = ('prior', 'cell', 'frozen')
FIT = '17b7bd24eb09bc9601b1eaa3dcf7c45d40af4d2c94aacd5c1e63aff0ba8db248'


def policy():
    data = library.FIT.read_bytes()
    assert sha256(data).hexdigest() == FIT
    arm = json.loads(gzip.decompress(data))['archive'][14]
    assert arm['cell'] == [3,2]
    return np.array(arm['gains'])


def choice(start):
    return float(np.mean(start[:24].reshape(3,8)[:,:3].sum(1)))


def select(mode, key):
    if mode == 'prior':
        return False
    if mode == 'cell':
        return True
    if mode in ('frozen','select'):
        return bool(key > .45)
    raise ValueError(mode)


def curves(index):
    rng = np.random.default_rng(1765500+index)
    j = index%8
    slow = np.full(3, (j//2)%2 == 0)
    if index//8 == 2:
        slow[(index+index//4)%3] ^= True

    def transient(freq, delay, damping):
        t = freq*np.maximum(0., np.arange(1,10)-delay)
        b = np.sqrt(1-damping**2)
        return 1-np.exp(-damping*t)*(np.cos(b*t)+damping*np.sin(b*t)/b)

    y = transient(np.where(slow[:,None],rng.uniform(.60,1.09,(3,1)),rng.uniform(1.28,2.28,(3,1))),
                  np.where(slow[:,None],rng.uniform(.71,1.72,(3,1)),rng.uniform(.02,.61,(3,1))),
                  rng.uniform(.43,.96,(3,1)))
    if index//8 in (1,2):
        other = transient(rng.uniform(.90,2.65,(3,1)),rng.uniform(.20,1.6,(3,1)),
                          rng.uniform(.23,.65,(3,1)))
        y += rng.uniform(.13,.35,(3,1))*(other-y)
    y[:,-1] = 1.
    return [y.tolist(), y.tolist()]


def profile(index):
    rng = np.random.default_rng(1765100+index)
    angle = (-1)**(index//4+index)*rng.uniform(.65,3.9)
    height = int(rng.integers(206,268))
    pose = (rng.uniform(-.008,.008),rng.uniform(-.008,.008),rng.uniform(-2.9,2.9))
    age = rng.uniform(.001,.024)
    level = None if index>=24 else (.62,.78)[(index+index//8)%2]
    return angle, height, pose, age, level


def launch(seed):
    rng = np.random.default_rng(1765200+seed)
    return rng.uniform(-.065,.065),np.r_[rng.uniform(-12.,12.), rng.uniform(-4.,4.,2)]


def group(index):
    return (index+index//4+index//8)%4


@contextmanager
def config(index):
    a, h, pos, age, level = profile(index)
    with (patch.multiple(setup, FIRST=FIRST+index-9*group(index), ANGLES=((a,a),)*4,
                         HEIGHTS=[[h]*9 for _ in range(4)], AGE=(age,)*4,
                         placement=lambda g:pos, curves=lambda g:curves(index), launch=launch),
          patch.object(base,'level',lambda g,j: None if j==8 else level), setup.config()):
        yield


def path(index, mode):
    return ROOT/f'{mode}-{index}.json.gz'


@contextmanager
def condition(index, mode, receipts, log=None):
    assert 0<=index<28 and mode in (MODES if index<24 else ('select',))
    g = group(index)
    constants = source.learned()
    with config(index), setup.condition(g,'prior',receipts,log) as ctx:
        episode = ctx.play.episode
        key, (side, _), wrist, offset = ctx.play.offers(g)[0]
        assert key[0]['seed'] == FIRST+index and key[3] == 0
        offers = [(key,(side,FIRST+index),wrist,offset)]

        @contextmanager
        def wrap(engine,*args):
            pending = None

            def send(header,sample):
                nonlocal pending
                if sample is not None and pending is not None:
                    sample = dict(sample, fromReady=pending)
                    pending = None
                return engine(header,sample)

            with episode(send,*args) as data:
                initial = data[0]
                start = source.state(initial,'table',None,constants)
                use = select(mode,choice(start))
                pending = dict(state=start.tolist(),freeze=mode=='frozen',
                               cell=policy().tolist() if use else None)
                initial['local_body'][:] = start[:24].reshape(3,8)[:,:3].sum(1).tolist()
                yield data
                assert pending is None

        with patch.multiple(ctx.play, offers=lambda _:offers, path=lambda _:path(index,mode),
                            episode=wrap, SCRIPT=JS.stem):
            yield ctx


def sources():
    return [*setup.inputs(), Path(__file__), JS, ROOT/'PROTOCOL.md', library.FIT,
            source.JS, source.TRAIN, *(Path(m.__file__) for m in
            (source,source.source,train,train.previous,base.prev,library)),
            *(JS.with_name(n+'.cjs') for n in ('stopping_play','position_response',
              'rate_feedback','motor_recourse','shared_opening'))]


def generate(i, mode, pins):
    before = base.gap.job.base.cpu()
    assert not path(i,mode).exists()
    receipts,log = [],[]
    with condition(i,mode,receipts,log) as ctx:
        ctx.play.generate(group(i))
    assert len(receipts) == len(log) == 1
    with (ROOT/f'cost-{mode}-{i}.json').open('x') as f:
        json.dump(dict(cpu=base.gap.job.base.cpu()-before, pins=pins|base.src.pins([path(i,mode)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(i,mode,base.gap.job.base.cpu(),flush=True)


if __name__ == '__main__':
    pins = base.src.pins(sources())
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        for mode in MODES if i<24 else ('select',):
            generate(i,mode,pins)
