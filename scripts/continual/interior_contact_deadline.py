"""CL1905. Preserve the original commands up to each possible decision time."""
from pathlib import Path
import sys

import numpy as np

from . import interior_contact_native as native, pulse_feedback as grid
from .interior_contact_native import ROOT, pins, cpu, read, digest, study, fit

PLAN = ROOT/'DEADLINE.md'
LOCK = 'f29e3338cd92d9fb12b60a1e2e7472a6de980a4ecce9306fe48ac3d9da2c9ce5'
OUT = ROOT/'clock.json.gz'
DENSE = tuple(j/10 for j in range(-10, 11))


def wait(old, goal, initial, limits, delays):
    """Reference-space catch-up, independent per actuator and speed bounded."""
    step, lo, hi = limits
    target = initial.copy()
    current = initial.copy()
    result = goal.copy()
    for k, u in enumerate(goal):
        target = np.clip(target+step*u, lo, hi)
        correction = np.clip((target-current)/step, -.8, .8)
        result[k] = np.where(delays == 0, u, np.where(k < delays, old[k], correction))
        current = np.clip(current+step*result[k], lo, hi)
    return result


def timing(case):
    i, j, start, at, _, _, p, grade = case
    obs = p['obs']
    credit = next(k for k in range(start, at+1) if obs[k][0])
    inward = next(k for k in range(credit, at+1) if obs[k][1] and obs[k][1][4] < -.85)
    return dict(credit=credit, inward=inward, impact=grade['far_contact']['step'], cue=at, start=start)


def task(case, row, limits, deliver):
    i, j, start, at, early, s, p, grade = case
    assert (row['i'], row['j']) == (i, j)
    sol = row['groups']['early_front'][0]
    old, goal = [np.asarray(x['tape']) for x in (row['baseline'], sol)]
    initial = early['ref'][:5]

    def evaluate(tape, heights):
        v = deliver(early, s, tape, at-start, heights)
        return dict(reason=v['reason'], grades=v['grades'])

    dense = {}
    for rounded in (False, True):
        for name, tape in (('base', old), ('front', goal)):
            rates = grid.quantize(initial, limits, tape) if rounded else tape
            dense[('grid_' if rounded else '')+name] = evaluate(rates, DENSE)
    times = timing(case)
    entry = dict(i=i, j=j, dense=dense, times=times)
    if not fit.stable(sol):
        return entry
    trials = []
    for d in range(at-start+1):
        x = wait(old, goal, initial, limits, np.full(5, d))
        np.testing.assert_array_equal(x[:d], old[:d])
        trials.append(evaluate(x, native.HEIGHTS))
    assert trials[0]['grades'] == sol['grades']
    latest = max(k for k, v in enumerate(trials) if fit.stable(v))
    delayed = wait(old, goal, initial, limits, np.full(5, latest))
    held = []
    for joint in range(5):
        delays = np.zeros(5)
        delays[joint] = times['inward']-start
        held.append(evaluate(wait(old, goal, initial, limits, delays), native.HEIGHTS))
    entry.update(trials=trials, held=held, latest=start+latest, latest_tape=delayed.tolist(),
                 latest_dense=evaluate(delayed, DENSE), public=p['obs'][start:start+latest+1])
    return entry


def run():
    assert not OUT.exists() and digest(PLAN) == LOCK
    files = {Path(__file__), Path(grid.__file__), Path(grid.sensor.__file__), PLAN, native.OUT}
    prior = read(native.OUT)
    assert all(digest(k) == v for k, v in prior['pins'].items())
    cases = native.inputs(files)
    rows = []
    with native.court(files) as (limits, deliver, _, checks):
        for row, case in zip(prior['rows'], cases, strict=True):
            first = row['groups']['early_front'][0]
            if row['baseline']['grades'][0]['win'] or not first['grades'] or not all(
                    g['win'] for g in first['grades']):
                continue
            v = task(case, row, limits, deliver)
            rows.append(v)
            print(v['i'], v['times'], v.get('latest'), [sum(g['win'] for g in t['grades'])
                  for t in v['dense'].values()], [fit.stable(t) for t in v.get('held', [])],
                  len(checks), cpu(), flush=True)
    study.save(OUT, dict(rows=rows, pins=pins(files), checks=len(checks), heights=DENSE, cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
