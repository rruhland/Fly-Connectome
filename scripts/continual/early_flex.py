"""CL475. Early arm authority on low descending forecast shots."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import late_axis as worker

ROOT = Path('artifacts/cl475_early_flex')
CHANGES = [(0., 0.), (-.16, 0.), (.16, 0.)] + [
    (p, d-p) for p in (-.16, 0., .16) for d in (-.06, 0., .06) if p or d]


def low(f):
    return f[1] < 1. and f[5] < 0.


def options(u, stride, f):
    if not low(f):
        return u[None]
    k = round(60*f[2])-5
    assert 0 < k <= len(u)-8
    path = np.repeat(u[None], len(CHANGES), axis=0)
    for v, (early, late) in zip(path, CHANGES, strict=True):
        v[:k, 3] += early / (k*stride[3])
        v[k:k+8, 3] += late / (8*stride[3])
    return np.clip(path, -.8, .8)


def run(slot):
    write = worker._write
    def generate(u, player, p, t, r):
        return options(u, player.limits[0, :5], r['choice']['f'])
    def save(path, data):
        f = Path(__file__)
        data['pins'][str(f.resolve().relative_to(Path.cwd()))] = worker.digest(f)
        write(path, data)
    with patch.object(worker, '_write', save):
        worker.run(slot, ROOT, generate)


if __name__ == '__main__':
    run(int(sys.argv[1]))
