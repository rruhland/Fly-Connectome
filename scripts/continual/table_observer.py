"""CL1750. Transfer at the first contact with an unfamiliar arm."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import adaptive_level as setup, body_diversity as source
from .adaptive_level import base
from .ready_position_trial import learned, train, TRAIN, run

ROOT = Path('artifacts/cl1750_table_observer')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('prior', 'cold', 'table', 'frozen')


def state(initial, mode, prior, constants):
    r = initial['prefix']['prep']
    u = np.array([t['issued'][1:4] for t in [initial['idle'][-1], *r[:-1]]])/run.STEP
    q = np.array([t['encoder'][1:4] for t in r])/run.STEP
    assert len(u) == 60 and abs(np.diff(u, axis=0)).max() <= 2
    if mode == 'cold':
        raw = source.prior({}, 'cold')
        mean = np.array(raw['mean']).reshape(3, 8)
        covariance = np.broadcast_to(np.eye(8)*4*run.STEP**2, (3, 8, 8))
        return np.r_[train.condition(u, q, mean, covariance).ravel(), np.array(raw['P']).ravel()]
    if mode == 'prior':
        return prior
    return train.initial(u, q, constants)[4]


def curves(index):
    rng = np.random.default_rng(1750500+index)
    slow = (index%4 < 2) != bool(index//4%2)
    w = rng.uniform(*((.64, 1.06) if slow else (1.23, 2.15)), (3, 1))
    lag = rng.uniform(*((.72, 1.65) if slow else (0., .55)), (3, 1))
    z = rng.uniform(.44, .94, (3, 1))
    t = w*np.maximum(0., np.arange(1, 10)-lag)
    k = np.sqrt(1-z*z)
    y = 1-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)
    y[:, -1] = 1.
    return [y.tolist(), y.tolist()]


def profile(index):
    rng = np.random.default_rng(1750100+index)
    angle = (-1)**(index+index//8)*rng.uniform(.9, 3.8)
    height = int(rng.integers(207, 266))
    placement = (rng.uniform(-.007, .007), rng.uniform(-.007, .007), rng.uniform(-2.8, 2.8))
    age = rng.uniform(.002, .023)
    level = None if index >= 16 else (.62, .78)[(index+index//4)%2]
    return angle, height, placement, age, level


def launch(seed):
    rng = np.random.default_rng(1750200+seed)
    return rng.uniform(-.063, .063), np.r_[rng.uniform(-11., 11.), rng.uniform(-3., 3., 2)]


@contextmanager
def config(index):
    a, h, pos, age, level = profile(index)
    with (patch.multiple(setup, FIRST=175001+36*(index//4), ANGLES=((a, a),)*4,
                         HEIGHTS=[[h]*9 for _ in range(4)], AGE=(age,)*4,
                         placement=lambda g: pos, curves=lambda g: curves(index), launch=launch),
          patch.object(base, 'level', lambda g, j: None if j == 8 else level),
          setup.config()):
        yield


def path(index, mode):
    return ROOT/f'{mode}-{index}.json.gz'


@contextmanager
def condition(index, mode, receipts, log=None):
    assert mode in MODES and 0 <= index < 20 and (index < 16 or mode == 'table')
    g = index%4
    constants = learned()
    prior = run.start(1)[0]
    with config(index), setup.condition(g, 'prior', receipts, log) as ctx:
        episode = ctx.play.episode
        key, (side, _), wrist, offset = ctx.play.offers(g)[0]
        assert key[0]['seed'] == 175001+9*index and key[3] == 0
        offers = [(key, (side, 175000+index), wrist, offset)]

        @contextmanager
        def wrap(engine, *args):
            pending = None

            def send(header, sample):
                nonlocal pending
                if sample is not None and pending is not None:
                    sample = dict(sample, fromReady=pending)
                    pending = None
                return engine(header, sample)

            with episode(send, *args) as data:
                initial = data[0]
                start = state(initial, mode, prior, constants)
                pending = dict(state=start.tolist(), freeze=mode == 'frozen')
                initial['local_body'][:] = start[:24].reshape(3, 8)[:, :3].sum(1).tolist()
                yield data
                assert pending is None

        with patch.multiple(ctx.play, offers=lambda _: offers, path=lambda _: path(index, mode),
                            episode=wrap, SCRIPT=JS.stem):
            yield ctx


def generate(index, mode):
    files = [*setup.inputs(), Path(__file__), JS, ROOT/'PROTOCOL.md', TRAIN,
             *(Path(m.__file__) for m in (source, train, train.previous, base.prev)),
             JS.with_name('stopping_play.cjs'), JS.with_name('position_response.cjs')]
    receipts, log = [], []
    assert not path(index, mode).exists()
    with condition(index, mode, receipts, log) as ctx:
        ctx.play.generate(index%4)
    assert len(receipts) == len(log) == 1
    with (ROOT/f'cost-{mode}-{index}.json').open('x') as f:
        json.dump(dict(cpu=base.gap.job.base.cpu(), pins=base.src.pins(files+[path(index, mode)]),
                       curves=curves(index), receipts=receipts, log=log), f, allow_nan=False)
        f.write('\n')
    print(index, mode, base.gap.job.base.cpu(), flush=True)


if __name__ == '__main__':
    generate(int(sys.argv[1]), sys.argv[2])
