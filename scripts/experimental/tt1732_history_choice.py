"""Substitute the new early observation in the paired reward learner."""
from pathlib import Path

import numpy as np

from . import tt1731_warning_actions as W, tt1602_transfer_values as V
from .tt4_transfer_trial import _hash, _read, _write

H = W.H
ROOT = Path('artifacts/tt1732_history_choice')
PRACTICE = ROOT.parent/'tt1651_shared_strokes/summary.json'
ROLES = ('prior', 'online', 'frozen', 'cold', 'shuffled', 'greedy')


def compare(train, test, key):
    # TT1602 has width four. Doubling the feature vector reproduces width two.
    scaled = 1. if key == 'early' else 2.
    x = scaled*np.asarray([r[key] for r in train])
    y = np.array([r['legal'] for r in train], float)
    models = [V.Values(x, y, mode) for mode in ROLES]
    out = []
    for r in test:
        q = scaled*np.asarray(r[key])
        picks = [m.choose(q) for m in models]
        paid = [r['legal'][i] for i in picks]
        for m, a, ok in zip(models, picks, paid, strict=True):
            m.feedback(q, a, ok)
        out.append(dict(prefix=r['prefix'], picks=picks, paid=paid))
    return dict(stats=V.stats(out), rows=out)



def audit(train, test):
    # Remove one entire previous launch and regenerate choices and updates.
    # The last visit was selected after inspecting the later outcomes.
    last = test[-1]
    assert last['launch'] == 4853
    rows = []
    for drop in [None] + sorted({r['launch'] for r in test[:-1]}):
        past = [r for r in test[:-1] if r['launch'] != drop]
        out = compare(train, past + [last], 'history')['rows'][-1]
        rows.append(dict(drop=drop, pick=out['picks'][1], paid=out['paid'][1]))
    return dict(launch=last['launch'], prefix=last['prefix'], rows=rows)


def report():
    s = _read(PRACTICE)
    observed = {**H.collect(H.historical()), **H.collect(H.later())}
    for k, cases in observed.items():
        if k not in ('mixed', '1502', '1543', '1605', '1652'):
            continue
        archive = (_read(W.RANKED)['rows'] if k == '1652'
                   else [r for r in s['rows'] if r['panel'] == k])
        for r, a in zip(cases, archive, strict=True):
            assert r['launch'] == a['launch'] and r['fault'] == int(not a['legal'][0])
            if k != '1652':
                assert r['early'] == a['early'] and r['release'] == a['release']
            r['legal'] = a['legal'] if k == '1652' else a['legal'][:1]+a['legal'][6:]
            r['prefix'] = a['prefix']
    train = observed['mixed'] + observed['1502']
    results = {}
    for name, test in [('replication', observed['1543'] + observed['1605']),
                       ('later', observed['1652'])]:
        assert len(H.disjoint(train, test)) == len(train) == 97
        results[name] = {key: compare(train, test, key) for key in W.NAMES}
    assert results['replication']['early']['stats'] == s['learned']['policy']
    sources = [PRACTICE, W.RANKED, H.PLAN, Path(H.__file__), Path(W.__file__),
               Path(V.__file__), Path(__file__)]
    return dict(roles=list(ROLES), results=results, audit=audit(train, observed["1652"]),
                pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in sources})


if __name__ == '__main__':
    data = report()
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json', data)
    for n, results in data['results'].items():
        for key, r in results.items():
            print(n, key, r['stats'])
