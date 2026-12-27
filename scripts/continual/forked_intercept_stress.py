"""CL1912. Hold the observed responses fixed during height and retention checks."""
from pathlib import Path
import sys

import numpy as np

from . import forked_intercept_exchange as game, pulse_feedback as grid
from .forked_intercept_exchange import ROOT, test, native, read, cpu, digest, pins, study

DENSE = [i/10 for i in range(-10, 11)]
OUT = ROOT/'stress.json.gz'


def movement(bank, obs, limits, radius=1.5, delay=0, reverse=False):
    ref = np.asarray(obs[0][3])
    agent, k, d = bank.recall(ref, obs[0][1], limits, radius, delay, reverse)
    info = dict(selected=k, dist=d)
    if agent is None:
        return None, info
    rates = test.action.rollout(agent, (v[1] for v in obs), ref, limits)
    return rates, dict(info, read=agent.read, branch=agent.branch)


def evaluate(deliver, case, state, tape, heights):
    _, _, start, at, early = case[:5]
    n = at-start+46
    x = np.pad(tape[:n], ((0, max(0, n-len(tape))), (0, 0)))
    trial = deliver(early, state, x, at-start, heights)
    return {k: v for k, v in trial.items() if k not in ('q', 'history')}


def controls(prior, items, bank, limits, deliver, files):
    examples = []
    for case in native.inputs(files):
        i, j, start, at, early, state, p, grade = case
        if any(case[:2] == item[0][:2] for item in items):
            continue
        obs = p['obs'][start:]
        rates, info = movement(bank, obs, limits)
        row = dict(i=i, j=j, base=grade['near_landed'], info=info)
        if rates is not None:
            row['trial'] = evaluate(deliver, case, state, rates, [0.])
        examples.append(row)
    return examples


def run():
    assert not OUT.exists()
    files = {Path(__file__), Path(grid.__file__), game.OUT}
    prior, items = game.practice(files)
    active = read(game.OUT)
    assert all(digest(k) == h for k, h in active['pins'].items())
    bank = game.lessons(prior, items)
    rows = []
    with native.court(files) as (limits, deliver, _, checks):
        for r in active['rows']:
            case, pair, states = next(it for it in items if it[0][0] == r['i'])
            alt = int(r['alternate'])
            obs = r['obs']
            rates, info = movement(bank, obs, limits)
            n = min(len(rates), len(r['actions']))
            np.testing.assert_array_equal(rates[:n], r['actions'][:n])
            issued = grid.quantize(np.array(obs[0][3]), limits, rates)
            row = dict(i=r['i'], j=r['j'], alt=alt, info=info)
            for k, x in (('continuous', rates), ('rounded', issued)):
                row[k] = evaluate(deliver, case, states[alt], x, DENSE)
            withheld = game.lessons(prior, items, omit=r['i'])
            for k, model, options in [('late', bank, dict(delay=4)), ('wrong', bank, dict(reverse=True)),
                                      ('omit', withheld, {}), ('nearest', withheld, dict(radius=np.inf))]:
                x, meta = movement(model, obs, limits, **options)
                if x is None:
                    _, _, start, at, _, _, point, _ = case
                    # No intervention. The previous direct proposal is available on original shots only.
                    row[k] = dict(info=meta, abstained=True)
                else:
                    trial = evaluate(deliver, case, states[alt], x, [0.])
                    row[k] = dict(info=meta, abstained=False, **trial)
            rows.append(row)
            print(row['i'], alt, [sum(g['win'] for g in row[k]['grades']) for k in ('continuous', 'rounded')],
                  len(checks), cpu(), flush=True)
        other = controls(prior, items, bank, limits, deliver, files)
    study.save(OUT, dict(rows=rows, other=other, heights=DENSE, pins=pins(files), cpu=cpu(), checks=len(checks)))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
