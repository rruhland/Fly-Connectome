"""CL1732. Verify direct choices on public inputs and remove each practice launch."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time

import numpy as np

from . import moving_pairs_choice as choice, moving_pairs_score as study
from .moving_pairs_score import ROOT, score, load

SCORES = ROOT/'results.json.gz'
LIMITS = Path('artifacts/cl1634_late_meeting/trials.json.gz')
SHIFT = Path('artifacts/cl159_signed_gap/observations.npz')
BANK = [Path(f'artifacts/cl908_intercept_memory/train-{i}.npz') for i in range(4)]


def prune(data, practice):
    ids = [r['id'] for r in practice]
    rows = data['rows']
    results = []
    for uid in sorted(set(ids)):
        prior = [pair for game, pair in zip(ids, data['prior'], strict=True) if game != uid]
        decisions = study.replay(rows, prior, 'online')
        flags = [d[0] for d in decisions]
        stats = score.summary([dict(r, motion=[]) for r in rows], decisions)
        changes = [[r['id'], r['leg']] for r, k in zip(rows, flags, strict=True)
                   if r['legal'][k] != r['legal'][0]]
        results.append(dict(omit=uid, kept=len(prior), stats=stats, changed=changes))
    return results


def verify(data, trials, body):
    limits = np.asarray(load(LIMITS)['limits'])
    early = load(score.EARLY)['rows']
    archive = load(score.TRIALS)
    budget = np.asarray(archive['budget'])
    with np.load(SHIFT) as f:
        shift = f['shift']
    records = []
    for path in BANK:
        with np.load(path) as f:
            records.append((f['keys'], f['coordinates']))
    bank = tuple(map(np.vstack, zip(*records, strict=True)))
    actor = choice.Ending(bank, body.Arm(), shift, budget, limits, data['prior'])
    cases = iter(trials)
    latency = {'ordinary': [], 'warning': []}
    for public, rate, row, decision in zip(early, archive['rows'], data['rows'],
                                            data['decisions']['online'], strict=True):
        assert all(public[k] == row[k] for k in ('panel', 'leg', 'id'))
        first = np.asarray(public['ref'])
        f = np.asarray(public['f'])
        step, lo, hi = limits
        u = np.asarray(rate['rates_pred'][3])
        lead = public['lead']
        area = choice.moving_pairs.ramp(np.arange(lead+1), 4.)
        path = np.clip(first+area[:, None]*np.clip(u, -.55*step, .55*step), lo, hi)
        current, inc = path[-1], path[-1]-path[-2]
        t0 = perf_counter_ns()
        replacement, probs, proposed = actor.choose(f, first, current, inc)
        elapsed = (perf_counter_ns()-t0)*1.e-6
        use = replacement is not None
        assert [use, *probs] == decision
        if row['gap'] > .055:
            raw = next(cases)
            assert raw['id'] == row['id'] and raw['leg'] == row['leg']
            np.testing.assert_array_equal(proposed[:72-lead], raw['rates'][1][lead:])
            latency['warning'].append(elapsed)
        else:
            assert proposed is None
            latency['ordinary'].append(elapsed)
        actor.observe(row['legal'][use])
    assert next(cases, None) is None
    return {k: dict(n=len(v), ms=np.percentile(v, [50, 99, 100]).tolist(),
                    slow=sum(x > 1000/60 for x in v)) for k, v in latency.items()}


def main():
    from scripts.experimental import tt1065_rotary_transfer as body
    data = load(SCORES)['direct']
    native = load(study.NATIVE)['rows']
    count = len(data['prior'])
    checks = dict(practice_deletion=prune(data, native[:count]), times=verify(data, native[count:], body))
    files = [Path(__file__), Path(choice.__file__), Path(choice.rim_target.__file__),
             Path(body.__file__), body.MODEL, *BANK, SHIFT, LIMITS, SCORES, score.EARLY, ROOT/'CHECK.md']
    checks['pins'] = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    checks['cpu'] = process_time()
    with (ROOT/'checks.json').open('x') as f:
        json.dump(checks, f, indent=2, allow_nan=False)
        f.write('\n')
    print(checks['times'], process_time())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
