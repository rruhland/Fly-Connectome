"""CL1736. Public timing evidence in the CL1726 adaptive player."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import adaptive_level as setup, local_timing as train
from .adaptive_level import base, curves
from .local_timing import base as observe

ROOT = Path('artifacts/cl1736_coupled_timing')
JS = Path(__file__).with_suffix('.cjs')
FIT = train.ROOT/'fit.json'
MODES = ('prior', 'adapt', 'clock', 'both')


def path(g, mode):
    return ROOT/f'{mode}-{g}.json.gz'


def signal(initial, constants):
    prep = initial['prefix']['prep']
    q = np.array([t['encoder'][1:4] for t in prep])/observe.run.STEP
    u = np.array([t['issued'][1:4] for t in [initial['idle'][-1], *prep[:-1]]])/observe.run.STEP
    return observe.cue(u, q, constants)


@contextmanager
def condition(g, mode, receipts, log=None):
    assert mode in MODES[2:]
    constants = observe.acquire.learned()
    with setup.condition(g, 'adapt' if mode == 'both' else 'prior', receipts, log) as sim:
        episode = sim.play.episode
        @contextmanager
        def wrap(engine, *args):
            pending = None

            def send(header, sample):
                nonlocal pending
                if sample is not None and pending is not None:
                    sample = dict(sample, clockInput=pending)
                    pending = None
                return engine(header, sample)

            with episode(send, *args) as data:
                pending = signal(data[0], constants)
                yield data
                assert pending is None

        with patch.multiple(sim.play, SCRIPT=JS.stem, episode=wrap, path=lambda _: path(g, mode)):
            yield sim


def inputs():
    return [*setup.inputs(), JS, FIT, ROOT/'PROTOCOL.md', Path(__file__), Path(train.__file__),
            Path(observe.__file__), Path(observe.acquire.__file__), Path(observe.acquire.train.__file__),
            observe.acquire.TRAIN, JS.with_name('rate_feedback.cjs'), JS.with_name('motor_recourse.cjs')]


if __name__ == '__main__':
    setup.train.generate(int(sys.argv[1]), sys.argv[2], sys.modules[__name__])
