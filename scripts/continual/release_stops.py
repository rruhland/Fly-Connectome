"""CL480. Can freeing the shoulder and elbow create usable drive?"""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import late_axis as worker

ROOT = Path('artifacts/cl480_release_stops')
ROLES = ('original', 'turn', 'drive', 'both', 'half', 'old', 'earlier')
READ = 18


def eligible(f):
    return f[1] < 1. and f[5] < 0. and -3.2 < f[4] < 0.


def update(x):
    if x is None or x[4] >= -.1:
        return None
    k = round(READ + 60*(-1.68-x[1])/x[4])
    return k if READ+3 < k <= 43 else None


def options(u, stride, f, x):
    if not eligible(f):
        return u[None]
    k = update(x)
    trials = np.repeat(u[None], len(ROLES), axis=0)
    if k is None:
        return trials
    side = np.sign(f[0])
    delta = np.array([-.085*side, 0., 0., .055, .045*side])
    for role, v in zip(ROLES[1:], trials[1:], strict=True):
        tick = round(60*f[2]) if role=='old' else k
        start = tick-(3 if role=='earlier' else 2)
        if start <= READ or tick+3 > len(v):
            continue
        if role!='drive':
            v[READ:start] += delta/(stride*(start-READ))
        if role!='turn':
            v[start:tick+3, 1:3] = [.17, .09]
        if role=='half':
            v[READ:] = (v[READ:]+u[READ:])*.5
    return np.clip(trials, -.8, .8)


def run(slot):
    write = worker._write
    def generate(u, player, p, t, r):
        return options(u, player.limits[0, :5], r['choice']['f'], p['obs'][t+READ][1])
    def save(path, data):
        f = Path(__file__)
        data['pins'][str(f.resolve().relative_to(Path.cwd()))] = worker.digest(f)
        write(path, data)
    with patch.object(worker, '_write', save):
        worker.run(slot, ROOT, generate)


if __name__=='__main__':
    run(int(sys.argv[1]))
