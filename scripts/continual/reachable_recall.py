"""CL482. Affine attention over achievable changes of joint references."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import late_axis as worker

ROOT = Path('artifacts/cl482_reachable_recall')
ROLES = ('original', 'reachable', 'reachable_feedback', 'feedback')


def project(values, start, limits):
    stride, lo, hi = limits[:, :5]
    ref = np.broadcast_to(start, (len(values), 5))
    out = np.empty_like(values)
    for idx in range(values.shape[1]):
        dest = np.clip(ref+stride*values[:, idx], lo, hi)
        out[:, idx] = (dest-ref)/stride
        ref = dest
    return out


def feedback(u, start, limits):
    stride, lo, hi = limits[:, :5]
    targets = np.clip(start + np.cumsum(u, axis=0)*stride, lo, hi)
    ref = start.copy()
    commands = []
    for target in targets:
        delta = np.clip((target-ref)/stride, -.8, .8)
        ref = np.clip(ref+stride*delta, lo, hi)
        commands.append(delta)
    return np.stack(commands)


def options(train, original, start, limits, choice):
    keys, values = train
    alt = worker.base.motor.recall(keys, project(values, start, limits),
                                   np.r_[choice['f'], choice['key']], 'small')
    return np.stack([original, alt, feedback(alt, start, limits), feedback(original, start, limits)])


def run(slot):
    write = worker._write
    train = worker.training(set())
    def generate(u, player, p, t, r):
        return options(train, u, np.array(p['obs'][t][3][:5]), player.limits, r['choice'])
    def save(path, data):
        f = Path(__file__)
        data['pins'][str(f.resolve().relative_to(Path.cwd()))] = worker.digest(f)
        write(path, data)
    with patch.object(worker, '_write', save):
        worker.run(slot, ROOT, generate)


if __name__=='__main__':
    run(int(sys.argv[1]))
