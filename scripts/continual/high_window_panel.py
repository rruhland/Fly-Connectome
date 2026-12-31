"""CL1951. Fixed policy, matched evidence and earlier online cue labels."""
from pathlib import Path
import sys
from time import thread_time_ns
import numpy as np

from . import high_window_control as control, high_window_practice as practice
from .high_window_practice import policy, native, ROOT, read, court, save, cpu
from .high_window_paths import digest

PLAN = ROOT / 'EVALUATE.md'
LOCK = '19c34b65a49a84405280b8aed6617bdc114c034d9b7b034feaaeb2ef8f8ff4e2'
ROLES = ('base', 'fixed', 'carry', 'reset', 'broad', 'first', 'merge')


class Predictor(control.Forecasts):
    def __init__(self, examples, role):
        self.minimum = 1.22 if role == 'broad' else 1.23
        self.raw = None
        super().__init__(examples, role)

    def predict(self, packet):
        estimate = super().predict(packet)
        self.raw = estimate.copy()
        # Preserve the calibration policy, imposing an additional abstention.
        if estimate[1] <= self.minimum:
            estimate[1] = min(estimate[1], 1.22)
        return estimate


def plans(m, p, start, limits, models, ordinary, bank):
    tick, credit = m['t'], m['credit']
    prefix = np.asarray(p['actions'][start:tick])[:, :5]
    assert not prefix[credit-start:].any()
    ready = np.array(p['obs'][credit][3][:5])
    np.testing.assert_array_equal(ready, p['obs'][tick][3][:5])
    f = np.array(m['f'])
    base = ordinary(m, ready, limits)
    subsequent = [r for r in p['placements']['delivered'][m['j']:m['j']+1]]
    assert len(subsequent) == 1
    available = p['actions'][tick:tick+len(base)]
    duration = len(available)
    if subsequent[0]['near_contact']:
        duration = min(duration, subsequent[0]['near_contact']['step']-tick)
    np.testing.assert_array_equal(base[:duration], np.array(available)[:duration, :5])
    tapes = {'base': np.vstack((prefix, base))}
    details = {'base': dict(active=False, sign=0., verified=duration)}
    for role, model in models.items():
        if m['j'] == 1:
            model.begin()
        count = len(model.examples[0])
        model.raw = None
        before = thread_time_ns()
        rates, actor, switched = control.prepare(m, p, limits, model, 'first' if role == 'first' else 'early')
        chosen = switched and role != 'merge'
        u = (policy.actions(f, actor.state, limits, bank, lag=1.) if chosen else
             policy.rejoin(base, actor.state-ready, f, limits))
        elapsed = (thread_time_ns()-before)/1000.
        tapes[role] = np.vstack((prefix[:credit-start], rates, u))
        details[role] = dict(n=count, sign=actor.sign, active=chosen, us=elapsed,
                             prediction=None if model.raw is None else model.raw.tolist())
    assert all(np.max(abs(x)) <= .8 and len(x) == tick-start+46 for x in tapes.values())
    return tapes, details


def evaluate(env, m, p, s, origin, start, tapes, details):
    lead = m['t']-start
    traces, branches, index = [], [], {}
    prefixes, unique = {}, {}
    for role, tape in tapes.items():
        key = tape.tobytes()
        if key not in unique:
            head = tape[:lead]
            if head.tobytes() not in prefixes:
                state, reason, history = env.advance(origin, s, head)
                if role == 'base':
                    assert reason is None
                    check = [x[2][:5] for x in p['obs'][start:m['t']+1]]
                    np.testing.assert_allclose(history, check, atol=1.e-7, rtol=0.)
                prefixes[head.tobytes()] = state, reason, len(traces)
                traces.append(dict(prefix=head.tolist(), q=np.asarray(history).tolist()))
            state, reason, which = prefixes[head.tobytes()]
            unique[key] = len(branches)
            result = dict(which=which, reason=reason, grades=[], tape=tape[lead:].tolist(), q=[])
            if not reason:
                result.update(env.trials(state, tape[None, lead:])[0])
            branches.append(result)
        index[role] = unique[key]
    old = branches[0]['grades'][0]
    outcome = p['placements']['delivered'][m['j']]
    assert old['win'] == m['won'] and old['hit'] == (outcome['near_contact'] is not None)
    return dict(m=m, start=start, index=index, details=details, traces=traces, branches=branches)


def winner(row, role, k=0):
    branch = row['branches'][row['index'][role]]
    return bool(not branch['reason'] and branch['grades'][k]['win'])


def run(panel=914, source=native.recovery):
    target = ROOT / f'panel_{panel}.json.gz'
    assert not target.exists() and digest(PLAN) == LOCK
    files = {PLAN, Path(__file__), Path(control.__file__), ROOT/'calibrate.json.gz', practice.OUT}
    ordinary, predictor, bank = practice.model(files)
    models = {role: Predictor(predictor, role) for role in ROLES[1:]}
    rows = []
    with court(files) as data:
        env = native.Court(data, files)
        for m, p, s, origin, start in source(panel, files):
            tapes, details = plans(m, p, start, env.limits, models, ordinary, bank)
            row = evaluate(env, m, p, s, origin, start, tapes, details)
            rows.append(row)
            if len(rows)%15 == 0 or len(row['branches']) >= 3:
                print(panel, len(rows), m['uid'], m['j'], ''.join('W' if winner(row, role) else '-'
                      for role in ROLES), round(cpu(), 2), flush=True)
        assert len(rows) == {914: 113, 1102: 115}[panel]
        print({role: sum(winner(row, role) for row in rows) for role in ROLES}, flush=True)
        save(target, files, rows=rows, checked=env.checked, limits=env.limits.tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
