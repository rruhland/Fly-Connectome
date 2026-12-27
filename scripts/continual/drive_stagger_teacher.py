"""CL1900. Diagnostic search over independent position and speed changes."""
from pathlib import Path
import sys

import numpy as np

from . import drive_stagger_native as lab
from .drive_stagger_native import read, pins, digest, cpu, study, policy, grid, PREFIX
from .return_effect import pulse

PLAN = policy.ROOT/'TEACHER.md'
LOCK = '44bb8f42bd109374809d95a866d3a4e2e19edb777ad2e06ba4d2a38b7ea794da'
OUT = policy.ROOT/'teacher.json.gz'
HEIGHTS = np.linspace(-1., 1., 21).tolist()
SCALE = np.array([.14, .105, .12, .24, .18, .012, .012, .012, .022, .017])


def apply(tape, f, limits, x):
    clock = np.clip(60*f[2]+2., PREFIX+5., 44.)
    profile = np.diff(pulse(len(tape), PREFIX, clock), axis=0)
    batch = tape+(profile@(x*SCALE).reshape(-1, 2, 5))/limits[0]
    return np.clip(batch, -.8, .8)


def quality(out):
    """Approach, hit, exit and award are available only in the diagnostic."""
    a = out['approach']
    hit = a[:, 18] == 1
    target = np.tile([0., 3.9, 2.65], (len(a), 1))
    target[:, 0] -= 1.45*a[:, 1]
    target[:, 2] -= 2.*(a[:, 3]-1.)
    error = np.linalg.norm(out['exit'][:, 2:5]-target, axis=1)
    gap = np.linalg.norm(a[:, 1:4]-a[:, 4:7], axis=1)
    score = np.where(hit, 6.-np.minimum(7., error)-18.*gap, -40.*gap)
    return np.nan_to_num(score, nan=-20.)+out['legal']*10.


def test(tapes, heights, ref, limits, proof):
    results = []
    for rounded in (False, True):
        x = tapes
        if rounded:
            x = np.stack([grid.quantize(ref, limits, tape) for tape in x])
        for mm in heights:
            out, q, steps = proof(x, mm)
            assert min(steps) > PREFIX and (q[:, :PREFIX+1] == q[:1, :PREFIX+1]).all()
            results.append(out['legal'].astype(bool).tolist())
    return results


def task(row, case, limits, proof):
    state, p, at, _, _ = case
    ref = np.asarray(p['obs'][at][3][:5])
    f, base = row['early'], state['proposal']
    rng = np.random.default_rng([1900, row['i']])
    center, cov = np.zeros(10), np.eye(10)
    history = []
    for k in range(8):
        x = np.clip(rng.multivariate_normal(center, cov, 56), -2.5, 2.5)
        x[0] = center
        tapes = apply(base, f, limits, x)
        out, q, steps = proof(tapes, 0.)
        assert min(steps) > PREFIX and (q[:, :PREFIX+1] == q[:1, :PREFIX+1]).all()
        if not k:
            lab.verify(row, out, q, steps, 0)
        value = quality(out)
        elite = x[np.argsort(-value)[:10]]
        center = elite.mean(axis=0)
        cov = .82*np.cov(elite.T)+.12*cov+.012*np.eye(10)
        history.append(dict(x=x.tolist(), value=value.tolist(), wins=out['legal'].astype(bool).tolist(),
                            hit=(out['approach'][:, 18] == 1).tolist()))
    scores = np.ravel([s['value'] for s in history])
    legal = np.ravel([s['wins'] for s in history])
    bank = np.vstack([s['x'] for s in history])
    choices = [0]
    for i in np.argsort(-scores):
        if legal[i] and not np.any(np.all(bank[choices] == bank[i], axis=1)):
            choices.append(int(i))
            if len(choices) == 9:
                break
    tapes = apply(base, f, limits, bank[choices])
    tests = test(tapes, [0., -1., 1.], ref, limits, proof)
    assert np.array_equal(tests[0], legal[choices])
    stable = np.flatnonzero(np.all(tests, axis=0))
    selected, sweep = None, []
    if len(stable):
        winner = int(stable[0])
        selected = choices[winner]
        sweep = test(tapes[[0, winner]], HEIGHTS, ref, limits, proof)
    return dict(i=row['i'], j=row['j'], f=f, history=history, choices=choices,
                tests=tests, selected=selected, sweep=sweep)


def run():
    assert not OUT.exists() and digest(PLAN) == LOCK
    files = {Path(__file__), PLAN, policy.OUT, Path('scripts/continual/return_effect.py')}
    cases, old = lab.inputs(files)
    timing = read(policy.OUT)
    assert all(digest(k) == v for k, v in timing['pins'].items())
    rows = []
    with lab.court(files, old) as (limits, proof, checks):
        for row, case in zip(old['rows'], cases, strict=True):
            if row['shared'] and not row['wins'][0][0]:
                step = task(row, case, limits, lambda tapes, mm: proof(case[0], tapes, mm))
                rows.append(step)
                print(row['i'], sum(sum(h['wins']) for h in step['history']),
                      np.sum(step['sweep'], axis=0), sum(checks), cpu(), flush=True)
                assert cpu() < 235.
    assert len(rows) == 9
    study.save(OUT, dict(rows=rows, heights=HEIGHTS, pins=pins(files), checks=sum(checks), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
