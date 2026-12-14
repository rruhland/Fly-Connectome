"""CL012. Trajectory variation during whole-stroke practice. Teacher only."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from .early_recovery import digest

ROOT = Path('artifacts/cl012_varied_practice')
REF = ROOT.parent/'tt2310_rapid_practice'
SEED = 23101213
HEIGHTS = (0., -.001, .001, -.0005, .0005, -.0015, .0015)
N = 14
ROLES = ('nominal', 'varied', 'tied')


def archive():
    f = REF/'carry.npz'
    assert json.loads(f.with_suffix('.json').read_text()) == dict(
        data=digest(f), plan=digest(REF/'protocol.json'))
    with np.load(f) as data:
        return dict(data)


def order(won, cost, tied):
    """Columns are original, lower, higher. Remove the TT1550 award offset."""
    assert won.shape == cost.shape == (8, 3) and np.isfinite(cost).all()
    quality = np.where(won, cost+20, 10. if tied else cost)
    return np.lexsort((quality.mean(1), quality.max(1), ~won[:, 0], -won.sum(1)))


def practice(i, evaluate, tied):
    rng = np.random.default_rng(SEED+i)
    center, cov = np.zeros(10), np.eye(10)
    trials = []
    for j, step in enumerate(rng.normal(size=(4, 24, 10))[:, :8]):
        delta = center + step @ np.linalg.cholesky(cov).T
        if j == 0:
            delta[0] = 0
        else:
            delta[:2] = elite
        won, cost = evaluate(delta)
        select = order(won, cost, tied)[:2]
        elite = delta[select]
        center = elite.mean(0)
        cov = .22*cov + .78*np.cov(elite.T) + .001*np.eye(10)
        trials.append(dict(delta=delta, won=won, cost=cost, select=select))
    return dict(best=elite[0], **stack(trials))


def stack(seq):
    return {k: np.stack([v[k] for v in seq]) for k in seq[0]}


def train(i, ref, score):
    cache = {}
    def observe(delta):
        # Share the identical first batch and any exact later repeats across arms.
        key = delta.tobytes()
        if key not in cache:
            obs = [score(delta, dz) for dz in HEIGHTS[:3]]
            cache[key] = tuple(np.stack(x, axis=1) for x in zip(*obs))
        return cache[key]
    records = stack([practice(i, observe, tied) for tied in (False, True)])
    for k, label in enumerate(('won', 'cost')):
        np.testing.assert_allclose(records[label][0, 0, :, 0], ref['curves'][i, 0, k, :8],
                                   atol=1e-8, rtol=0)
    return dict(**records, evaluations=len(cache)*24)


def grade(i, ref, score, lessons):
    # Identical adjustments have identical responses. Avoid repeated simulations.
    unique, index = np.unique(lessons.reshape(-1, 10), return_inverse=True, axis=0)
    wins = np.zeros((len(unique), len(HEIGHTS)), bool)
    wins[:, 0] = score(unique, 0.)[0]
    good = wins[:, 0]
    if good.any():
        for j, dz in enumerate(HEIGHTS[1:], 1):
            wins[good, j] = score(unique[good], dz)[0]
    receipt = wins[index].reshape(3, 15, len(HEIGHTS))
    np.testing.assert_array_equal(receipt[0, :, 0], ref['legal'][i])
    np.testing.assert_array_equal(receipt[0, :, 1:3], ref['shifts'][i])
    return dict(won=receipt, evaluations=len(unique)+6*good.sum())


def combine(phase):
    parts = []
    for slot in range(4):
        f = ROOT/f'{phase}-{slot}.npz'
        meta = json.loads(f.with_suffix('.json').read_text())
        assert meta['data'] == digest(f) and meta['plan'] == digest(ROOT/'PROTOCOL.md')
        with np.load(f) as data:
            parts.append(dict(data))
    idx = np.argsort(np.concatenate([p['i'] for p in parts]))
    data = {k: np.concatenate([p[k] for p in parts])[idx] for k in parts[0]}
    np.testing.assert_array_equal(data['i'], np.arange(N if phase == 'train' else 34))
    return data


def bank(ref, history):
    lessons = np.zeros((3, 15, 10))
    lessons[0] = ref['delta']
    lessons[1:, 1:] = history['best'].transpose(1, 0, 2)
    return lessons


def run(phase, slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s, tt2311_rapid_transfer as check
    ref = check.check('carry')
    assert s.SEED == SEED
    lessons = bank(ref, combine('train')) if phase == 'grade' else None
    a, motor, sim = s.L.setup(slot)
    items = s.cases(motor)
    rows = []
    with s.L.P.T.course(a), s.L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot, N if phase == 'train' else len(items), 4):
            r, cut, latch, reference, q, eta, base, key, _ = items[i]
            assert r['prefix'] == ref['prefix'][i]
            np.testing.assert_allclose(key, ref['keys'][i])
            np.testing.assert_allclose(base, ref['z'][i])
            def score(delta, dz):
                commands = s.P.T.motion(reference, motor.limits, q, eta, base+delta)
                state = s.A.shifted(a, cut, dz) if dz else cut
                result = s.D.score(a, sim, state, latch, commands)
                return result['legal'].astype(bool), s.P.T.C.F.B.cost(result)
            record = train(i, ref, score) if phase == 'train' else grade(i, ref, score, lessons)
            rows.append(dict(i=i, **record))
            print(phase, i, record['evaluations'], round(process_time()-start, 1), flush=True)
    f = ROOT/f'{phase}-{slot}.npz'
    np.savez_compressed(f, **stack(rows))
    meta = dict(plan=digest(ROOT/'PROTOCOL.md'), data=digest(f), cpu=process_time()-start)
    f.with_suffix('.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
