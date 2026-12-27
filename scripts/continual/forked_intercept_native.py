"""CL1912. Matched independent physical outcomes of the two practiced choices."""
from pathlib import Path
import json
import sys

import numpy as np

from . import forked_intercept_capture as capture, forked_intercept as action
from .forked_intercept_capture import ROOT, native, read, digest, cpu, study, pins

PLAN = ROOT/'CHOICE.md'
LOCK = 'b03322e461e9f5ec97c8964c2993f51320911a7ec2b087c9e098577241c9cc50'
OUT = ROOT/'paired.json.gz'


def cases(files):
    assert digest(PLAN) == LOCK
    prior = json.loads(capture.REPORT.read_bytes())
    assert all(digest(k) == h for k, h in prior['pins'].items())
    files.update((PLAN, Path(__file__), Path(action.__file__), capture.REPORT, *map(Path, prior['pins'])))
    with np.load(capture.OUT) as z:
        alt = [dict(zip(z.files, v), received=False, latch=False) for v in zip(*map(z.get, z.files))]
    for (case, pair), different in zip(capture.inputs(files), alt, strict=True):
        assert case[:2] == (different['i'], different['j']) and different['at'] == case[3]
        yield case, pair, [case[5], different]


def plans(solve, s, early, lead):
    result = []
    for role, info, rates in solve(s, early, lead):
        if role.startswith('early'):
            result.append(dict(info=info, rates=rates.tolist()))
    return result


def entry(case, pair, states, limits, setup, deliver):
    i, j, start, at, early = case[:5]
    lead = at-start
    ref = early['ref'][:5]
    original = plans(setup, states[0], early, lead)[0]
    options = plans(setup, states[1], early, lead)
    options.sort(key=lambda x: x['info']['family'] != 'back')
    # Store the practiced side of this movement, never a per-offer result.
    positive = bool(original['info']['target'][1] > 0)
    tests, index = [[], []], {}
    registry = [dict(), dict()]

    def grade(k, tape):
        key = tape.tobytes()
        if key not in registry[k]:
            rec = deliver(early, states[k], tape, lead)
            registry[k][key] = len(tests[k])
            tests[k].append(rec)
        return registry[k][key]

    def check(name, bank, w=.5, delay=0, reverse=False):
        branches, tapes, reads = [], [], []
        for k, replay in enumerate(pair):
            agent = action.Choice(bank, positive, ref, limits, w, delay, reverse)
            tape = action.rollout(agent, (o[1] for o in replay['seen']), ref.copy(), limits)
            branches.append(agent.branch)
            reads.append(agent.read)
            tapes.append(tape)
        stop = min(reads)+delay
        assert np.array_equal(tapes[0][:stop], tapes[1][:stop])
        index[name] = dict(branches=branches, reads=reads,
                           ids=[grade(k, tape) for k, tape in enumerate(tapes)])

    informed = [grade(0, np.asarray(original['rates']))]
    for k, opt in enumerate(options):
        bank = np.asarray([original['rates'], opt['rates']])
        informed.append(grade(1, bank[1]))
        if not k:
            index['informed'] = dict(ids=[informed[0], informed[1]])
            for l in range(2):
                index['fixed'+str(l)] = dict(ids=[grade(b, bank[l]) for b in range(2)])
            check('wrong', bank, reverse=True)
            check('late', bank, delay=4)
        for w in (.25, .50, .75):
            name = 'shared' if k == 0 and w == .50 else f'option{k}_{w}'
            check(name, bank, w)
    return dict(i=i, j=j, lead=lead, ref=ref.tolist(), first=original, options=options,
                positive=positive, informed=informed, index=index, tests=tests)


def coverage(row, role):
    return [sum(g['win'] for g in row['tests'][k][idx]['grades'])
            for k, idx in enumerate(row['index'][role]['ids'])]


def run():
    assert not OUT.exists()
    files = set()
    items = list(cases(files))
    rows = []
    with native.court(files) as (limits, deliver, setup, checks):
        for case, pair, states in items:
            row = entry(case, pair, states, limits, setup, deliver)
            rows.append(row)
            print(row['i'], row['index']['shared'], {k: coverage(row, k) for k in row['index']},
                  len(checks), cpu(), flush=True)
            if cpu() > 75.:
                break
    study.save(OUT, dict(rows=rows, limits=limits.tolist(), checks=len(checks), pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
