"""CL881. Rehearse coordinated pitch movement changes in a changed environment."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import racket_drive as source
from .racket_drive import job, fork

ROOT = Path('artifacts/cl881_joint_practice')


def variants():
    rng = np.random.default_rng(881)
    x = np.stack([(rng.permutation(32)+rng.random(32))/32 for _ in range(4)], axis=1)
    x[:, :2] = 5.*x[:, :2]-2.5
    x[:, 2:] = .7+2.1*x[:, 2:]
    return np.vstack(([0., 0., 1., 1.], x))


def adapt(tape, clock, variant):
    phase = np.arange(len(tape))-clock
    window = np.clip((10.-np.abs(phase))/6., 0., 1.)
    window = window*window*(3.-2.*window)
    window[:4] = 0.
    result = tape.copy()
    for axis, k in ((1, 0), (2, 0), (3, 1)):
        ticks = np.arange(len(tape))
        faster = np.interp(ticks+variant[k], ticks, tape[:, axis], right=0.)*variant[k+2]
        result[:, axis] += window*(faster-tape[:, axis])
    return result.clip(-.8, .8)


def practice(legal, costs):
    """Choose from practice receipts with minimum intervention as tie breaker."""
    return int(np.lexsort((np.arange(legal.shape[1]), costs.mean(0), -legal.astype(int).sum(0)))[0])


class Bank:
    def __init__(self, files, limits):
        files.update([Path(__file__), Path(source.__file__)])
        self.variants = variants()


def exercise(t, env, cut, key, tape, model, info, p):
    _, sim, arena = env
    u = np.stack([adapt(tape, 60*key[2], v) for v in model.variants])
    np.testing.assert_array_equal(u[0], tape)
    def actors(ids):
        return [lambda j, q, ref, i=i: u[i, j] for i in ids]
    with source.response(arena, sim, source.LEVELS['medium']):
        out, sent, q, steps = fork.evaluate(*env, cut, actors(range(len(u))))
        for i, n in enumerate(steps):
            np.testing.assert_array_equal(u[i, :n], sent[i, :n])
        awards = np.zeros((len(u), 3), bool)
        awards[:, 0] = out['legal']
        ids = np.flatnonzero(out['legal'])
        if len(ids):
            for k, dz in enumerate((-.001, .001), 1):
                other = t.A.shifted(arena, cut, dz)
                check, *_ = fork.evaluate(*env, other, actors(ids))
                awards[ids, k] = check['legal']
    return dict(**info, tape=tape.tolist(), awards=awards.tolist(), side=awards[:, 0].astype(int).tolist(),
                q=q.tolist(), steps=steps)


def run(slot):
    original = job.decisions

    def openings(*args):
        for item in original(*args):
            if item[-2]['leg'] == 0:
                yield item

    with (patch.multiple(job, ROOT=ROOT, exercise=exercise, decisions=openings),
          patch.object(job.bridge, 'Bank', Bank)):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
