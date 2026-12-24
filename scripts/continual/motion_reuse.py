"""CL884. Cross selected adjustments with all openings and perturbations."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import velocity_space as teacher
from .velocity_space import source, fork
from .racket_drive_score import audit

LESSONS = teacher.ROOT
ROOT = Path('artifacts/cl884_motion_reuse')
HEIGHTS = (0., -.001, .001, -.0005, .0005)


class Bank:
    def __init__(self, files, limits):
        files.update(Path(m.__file__) for m in (source, teacher, audit))
        files.add(Path(__file__))
        self.limits = limits
        self.rows = audit.load(LESSONS/'results.json', files)['rows']
        self.z = np.vstack([np.zeros(10), *[r['best'] for r in self.rows]])


def observe(env, cut, u):
    actors = [lambda j, q, ref, i=i: u[i, j] for i in range(len(u))]
    out, sent, _, steps = fork.evaluate(*env, cut, actors)
    for i, n in enumerate(steps):
        np.testing.assert_array_equal(sent[i, :n], u[i, :n])
    hit = out['approach'][:, 18] == 1
    return dict(legal=out['legal'].tolist(),
                tick=[float(a[0]*60) if h else None for h, a in zip(hit, out['approach'], strict=True)],
                landing=[a[:2].tolist() if np.isfinite(a[:2]).all() else None for a in out['landing']],
                exit=[a[2:5].tolist() if h and a[1]==1 else None for h, a in zip(hit, out['exit'], strict=True)])


def exercise(t, env, cut, key, tape, model, info, p):
    game = info['game']
    assert model.rows[game]['id'] == info['id']
    u = teacher.generate(cut.args[3], tape, 60*key[2], model.z, model.limits)
    records = {}
    for mode, value in source.LEVELS.items():
        with source.response(env[2], env[1], value):
            records[mode] = [observe(env, t.A.shifted(env[2], cut, dz) if dz else cut, u) for dz in HEIGHTS]
    awards = np.array([r['legal'] for r in records['medium']]).T
    return dict(**info, **records, side=awards[:, 0].astype(int).tolist(), awards=awards.tolist())


def run(slot):
    with patch.multiple(teacher, ROOT=ROOT, Bank=Bank, exercise=exercise):
        teacher.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
