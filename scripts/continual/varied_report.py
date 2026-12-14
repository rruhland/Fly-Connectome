"""CL012. Verify learning histories, isolated awards and transfer counts."""
from pathlib import Path
import json

import numpy as np

from . import varied_practice as v

ROOT = v.ROOT
N = v.N
METRICS = ('nominal', 'paired', 'stringent')


def validate(ref, history, results):
    np.testing.assert_array_equal(results[:, 0, :, 0], ref['legal'])
    np.testing.assert_array_equal(results[:, 0, :, 1:3], ref['shifts'])
    assert not np.any(results[..., 1:] & ~results[..., :1])
    assert np.all(results[:, :, 0] == results[:, :1, 0])
    for i in range(N):
        for k in range(2):
            stream = iter(zip(history['delta'][i, k], history['won'][i, k], history['cost'][i, k]))
            def replay(delta):
                old, won, cost = next(stream)
                np.testing.assert_allclose(delta, old, rtol=0, atol=1e-10)
                return won, cost
            lesson = v.practice(i, replay, bool(k))
            np.testing.assert_allclose(lesson['best'], history['best'][i, k], atol=1e-10)
            np.testing.assert_array_equal(lesson['select'], history['select'][i, k])
            training = lesson['won'][-1, lesson['select'][-1, 0]]
            np.testing.assert_array_equal(training & training[0], results[i, k+1, i+1, :3])
            np.testing.assert_allclose(lesson['cost'][0, :, 0], ref['curves'][i, 0, 1, :8],
                                       rtol=0, atol=1e-8)
    rows = json.loads((ROOT.parent/'cl007_early_recovery/cases.json').read_text())['cases']
    by_id = {r['prefix']: r for r in rows}
    cases = [by_id[p] for p in ref['prefix']]
    assert [r['panel'] for r in cases] == ['tt2260']*14+['tt2280']*10+['tt2290']*10
    launches = np.array([r['launch'] for r in cases])
    panels = [set(launches[s]) for s in (slice(N), slice(14,24), slice(24,None))]
    assert sum(map(len, panels)) == len(set(launches))
    return cases, launches


def eligible(launches):
    return np.column_stack([np.ones(N, bool), launches[:, None] != launches[None, :]])


def fixed(wins, mask):
    assert wins.shape == (N, N+1, 3) and mask.shape == (N, N+1)
    rates = (wins & mask[..., None]).sum(0) / mask.sum(0)[:, None]
    return max(range(N+1), key=lambda j: (rates[j, 1], rates[j, 0]))


def compare(y, control):
    assert y.shape == control.shape and y.shape[-1] == 3
    return {k: a.sum(axis=0).tolist() for k, a in dict(
        total=y, gained=y & ~control, lost=~y & control).items()}


def analyze(cases, launches, ref, history, results):
    # Arrival, method, correction, criterion.
    scored = np.stack([results[..., 0], results[..., :3].all(-1), results.all(-1)], -1)
    fast = ref['keys'][:, 4]*.65 <= -4.
    mask = eligible(launches[:N])
    training = np.arange(N)
    groups = dict(tt2280=np.arange(14,24), tt2290=np.arange(24,34), later=np.arange(14,34),
                  fast=np.flatnonzero(fast & (np.arange(34) >= N)))
    baseline = scored[:, 0, 0]
    own = scored[training, :, training+1]
    # Index each option only on other training launches, allowing TT2051 throughout.
    cross = (scored[:N] & mask[:, None, :, None]).any(2)
    summary = {}
    for k, name in enumerate(v.ROLES):
        table = scored[:, k]
        choice = fixed(table[:N], mask)
        coverage = table.any(1)
        panels = {}
        for label, idx in groups.items():
            panels[label] = dict(n=len(idx), unchanged=baseline[idx].sum(0).tolist(),
                fixed_vs_unchanged=compare(table[idx, choice], baseline[idx]),
                any_vs_nominal=compare(coverage[idx], scored[idx, 0].any(1)),
                paired=[[cases[i]['launch'], cases[i]['leg']] for i in idx if coverage[i, 1]])
        summary[name] = dict(choice=choice, own=compare(own[:, k], own[:, 0]),
            cross=compare(cross[:, k], cross[:, 0]), panels=panels)
    def covered(name, group, metric):
        return summary[name]['panels'][group]['any_vs_nominal']['total'][metric]
    candidate = summary['varied']
    gate = dict(source=candidate['own']['total'][2] >= summary['nominal']['own']['total'][2]+2,
                later=covered('varied','later',1) >= covered('nominal','later',1)+2,
                fast=candidate['panels']['fast']['any_vs_nominal']['gained'][1] > 0,
                stringent=covered('varied','later',2) >= covered('nominal','later',2),
                panels=all(covered('varied', p, 0) >= covered('nominal', p, 0) for p in ('tt2280','tt2290')))
    faults = covered('varied','later',1) >= covered('tied','later',1)+2
    curves = ref['curves'][:, :, 0].reshape(N, -1)
    return dict(criteria=METRICS, gates=gate, advance=all(gate.values()), fault_advantage=faults,
                nominal_solved_by_32=int(curves[:, :32].any(1).sum()), methods=summary,
                source_awards=own.astype(int).tolist(),
                source_trials_by_round=history['won'].all(-1).any(-1).sum(0).tolist())


def report():
    ref = v.archive()
    history, grades = v.combine('train'), v.combine('grade')
    cases, launches = validate(ref, history, grades['won'])
    result = analyze(cases, launches, ref, history, grades['won'])
    paths = [ROOT/'PROTOCOL.md', Path(__file__), Path(v.__file__), v.REF/'carry.npz',
             v.REF/'protocol.json', ROOT.parent/'cl007_early_recovery/cases.json']
    parts = sorted(ROOT.glob('*-?.npz'))
    paths.extend(parts)
    paths.extend(p.with_suffix('.json') for p in parts)
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())): v.digest(p) for p in paths}
    result['cpu'] = sum(json.loads(p.with_suffix('.json').read_text())['cpu'] for p in parts)
    result['native_calls'] = dict(train=int(history['evaluations'].sum()),
                                  grade=int(grades['evaluations'].sum()))
    return result


if __name__ == '__main__':
    results = report()
    (ROOT/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    print(results['gates'], results['fault_advantage'], results['nominal_solved_by_32'])
    for name, stats in results['methods'].items():
        print(name, stats['choice'], stats['own'], stats['cross'])
        for panel, fields in stats['panels'].items():
            print(panel, fields['any_vs_nominal'], fields['fixed_vs_unchanged'])
    print(results['cpu'], results['native_calls'])
