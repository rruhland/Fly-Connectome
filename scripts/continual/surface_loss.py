"""CL542. Infer surface response separately from table effort."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from . import table_reflex as reflex
from .table_reflex import job, prior, DATA

ROOT = Path('artifacts/cl542_surface_loss')
PASSIVE = Path('artifacts/cl405_experience_attention/fixed/live-1.json.gz')
ROLES = ('split', 'passive', 'shuffle')


def relative(data, groups=(0, 1, 2)):
    m = np.isin(data['a'], groups) & np.isfinite(data['target'][:, 1]).all(1)
    n, u, v = (data[k][m] for k in ('n', 'velocity', 'incoming'))
    w = data['target'][m, 1]
    return np.sum((u-v)*n, axis=1), np.sum((w-u)*n, axis=1)


def passive(games):
    pairs = []
    for g in games:
        for p in g['points']:
            for a, b in zip(p['obs'], p['obs'][1:]):
                x, y = a[1], b[1]
                if (x is not None and y is not None and max(x[4], y[4]) < -.85
                        and x[5] < -1 and y[5] > 1):
                    pairs.append((-x[5], y[5]))
    return np.asarray(pairs).T


def loss(approach, away):
    e = (approach@away)/(approach@approach)
    return (1.-e)/(1.+e)


def fit(data, role):
    effect = reflex.fit(data, role)
    if role == 'passive':
        with gzip.open(PASSIVE) as f:
            effect[0, 0] = loss(*passive(json.load(f)['games']))
    else:
        effect[0, 0] = loss(*relative(data))
    return effect


def transform(role, make, *args):
    step = reflex.transform(role, make, *args)
    with np.load(DATA) as z:
        step.__self__.player.effect = fit(z, role)
    return step


if __name__ == '__main__':
    job.run(int(sys.argv[1]), ROOT, ROLES, transform,
            (Path(__file__), Path(reflex.__file__), DATA, PASSIVE))
