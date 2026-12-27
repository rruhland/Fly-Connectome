"""CL1662 supplemental timing and attenuation at activation."""
import gzip
import json
from pathlib import Path

import numpy as np
from . import witness_exchange as study
from .witness_exchange import ROOT, prior, cpu_time, pins, fork, src

SCALES = [.25, .5, .75, 1.]
OFFSETS = [-2, -1, 0, 1, 2]


def shift(x, steps):
    """Positive steps delay an action change. Zero outside the donor."""
    if not steps:
        return x
    out = np.zeros_like(x)
    if steps > 0:
        out[:, steps:] = x[:, :-steps]
    else:
        out[:, :steps] = x[:, -steps:]
    return out


def sweep(test, r, donor):
    d = np.stack([x['solution']-x['baseline'] for x in donor])
    steps = np.stack([s*shift(d, h) for s in SCALES for h in OFFSETS])
    request = r['baseline']+steps.reshape(-1, *r['baseline'].shape)
    u = prior.project(r, r['start'], request)
    h = test(r['params'], u)
    n, _ = prior.score(h, r['deadline'])
    return n.reshape(len(SCALES), len(OFFSETS), len(donor))


def counts(n, rows):
    old = np.array([r['old'] for r in rows])
    return dict(total=int(n.sum()), pairs=int(sum(n >= 2)), triples=int(sum(n >= 3)),
                firstLost=int(sum((n == 0) & (old > 0))), pairLost=int(sum((n < 2) & (old > 1))),
                lowPairs=sum(int(x >= 2) for x, r in zip(n, rows, strict=True) if r['e'] == .62))


def aggregate(rows, key):
    values = []
    for r in rows:
        a = np.asarray(r['n'])
        pick = [r['donors'].index(i) for i in r['pick'][key]]
        values.append(a[:, :, pick].max(axis=2))
    n = np.stack(values)
    assert n.shape == (len(rows), len(SCALES), len(OFFSETS))
    return dict(grid=[[counts(n[:, i, j], rows) for j in range(len(OFFSETS))] for i in range(len(SCALES))],
                scale=counts(n[:, :, 2].max(1), rows), timing=counts(n[:, -1].max(1), rows),
                both=counts(n.max((1, 2)), rows))


def main():
    base, first = prior.ROOT/'results.json.gz', ROOT/'results.json.gz'
    files = [base, first, ROOT/'PHASE.md', Path(__file__), Path(study.__file__), Path(prior.__file__),
             *(src.path(g, 'carry') for g in range(4))]
    raw = {x['seed']: x for g in range(4) for x in
           json.loads(gzip.decompress(src.path(g, 'carry').read_bytes()))[:-1]}
    data = json.loads(gzip.decompress(first.read_bytes()))
    cases = {r['seed']: study.prepare(r, raw[r['seed']]) for r in json.loads(gzip.decompress(base.read_bytes()))['rows']
             if r['start'] is not None}
    rows = []
    with fork.runtime() as test:
        for r in data['rows']:
            t = cases[r['seed']]
            pick = r['pick']['active']
            ids = pick['external']
            donors = [cases[data['donors'][i]] for i in ids]
            assert all(d['group'] != t['group'] for d in donors)
            n = sweep(test, t, donors)
            np.testing.assert_array_equal(n[-1, 2], np.array(r['runs']['active']['difference'])[ids])
            rows.append(dict(seed=r['seed'], e=r['e'], old=r['old'], pick=pick, donors=ids, n=n.tolist()))
    summary = {k: aggregate(rows, k) for k in ('external', 'public', 'optical', 'arm', 'privileged', 'far')}
    result = dict(rows=rows, offsets=OFFSETS, scales=SCALES, summary=summary, pins=pins(files), cpu=cpu_time())
    with (ROOT/'phase.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
