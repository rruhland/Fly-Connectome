"""CL1679. Compare a later material cue with the most recent observed cue."""
import gzip
import json
from pathlib import Path

import numpy as np

from .arrival_transfer import ROOT, fold_ids, load, receipt, tree, encode


def previous(meta, band):
    """Do not bridge installations or infer a value for inactive films."""
    prior = {}
    result = []
    for r, b in zip(meta, band, strict=True):
        key = r['panel'], r['group']
        t, p = prior.get(key, (-1, -1))
        if t >= r['offer']:
            raise ValueError('Offers must be in order per installation')
        result.append(p)
        prior[key] = r['offer'], int(b)
    return np.array(result)


def leaves(x, late, past, n):
    z = tree.utility(n)

    def leaf(idx, opening=None):
        if not idx.any():
            raise ValueError('Empty donor subset')
        values = z[idx].copy()
        if opening is not None:
            values[:, np.arange(values.shape[1]) != opening] = -1.e4
        return tree.fit(x[idx], late[idx], values, cols=())

    all_rows = np.ones(len(x), dtype=bool)
    current = [leaf(late == b) for b in (0, 1)]
    forecast = [leaf(all_rows, c['a']) for c in current]
    assert all(c['a'] == f['a'] and c['b'][i] == f['b'][i]
               for i, (c, f) in enumerate(zip(current, forecast, strict=True)))
    return dict(pooled=leaf(all_rows), direct=[leaf(past == b) for b in (0, 1)],
                forecast=forecast)


def choose(models, last, revised):
    def pair(leaf):
        return leaf['a'], leaf['b'][int(revised)]
    base = models['pooled']
    return dict(pooled=pair(base), direct=pair(base if last < 0 else models['direct'][last]),
                persist=pair(base if last < 0 else models['forecast'][last]),
                flip=pair(base if last < 0 else models['forecast'][1-last]),
                future=pair(models['forecast'][int(revised)]))


def stats(rows):
    base = np.array([row['table']['pooled']['floor'] for row in rows])
    out = {}
    for key in rows[0]['table']:
        s = np.array([row['table'][key]['timed'] for row in rows])
        f = s.min((1, 2))
        d = f-base
        out[key] = dict(hits=f.sum(), first=(f > 0).sum(), pairs=(f >= 2).sum(),
                        triples=(f >= 3).sum(), nominal=s[:, :, 1].sum(0),
                        won=d.clip(min=0).sum(), lost=(-d).clip(min=0).sum(),
                        lost_first=((base > 0) & (f == 0)).sum(),
                        saved_first=((base == 0) & (f > 0)).sum())
    return out


def main():
    files = [Path(__file__), ROOT/'BAND.md', Path(__file__).with_name('arrival_transfer.py'),
             ROOT/'results.json.gz']
    audit = json.loads(gzip.decompress(files[-1].read_bytes()))
    meta, waits, x, late, n, _ = load(files)
    past = previous(meta, late)
    result = dict(known=(past >= 0).sum(), correct=(past == late).sum(),
                  agree=sum(b == (r['level'] == .78) for r, b in zip(meta, late, strict=True)))
    for split in ('setup', 'panel'):
        folds, rows = {}, []
        check = {r['seed']: r for r in audit[split]['rows']}
        for label, fit, test in fold_ids(meta, split):
            folds[label] = models = leaves(x[fit], late[fit], past[fit], n[fit])
            for i in test:
                choices = choose(models, past[i], late[i])
                offered = {key: receipt(n[i], v) for key, v in choices.items()}
                row = check[meta[i]['seed']]
                np.testing.assert_array_equal(offered['pooled']['timed'], row['table']['pooled']['timed'])
                rows.append(dict(seed=row['seed'], fold=label, last=past[i], revised=late[i],
                                 table=offered))
        result[split] = dict(folds=folds, rows=rows, stats=stats(rows))
        print(split, {k: tuple(int(s[t]) for t in ('hits', 'first', 'pairs', 'lost_first'))
                      for k, s in result[split]['stats'].items()})
    result.update(pins=tree.src.pins(files), cpu=tree.ref.job.cpu())
    with (ROOT/'band.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(result, default=encode, separators=(',', ':'),
                                           allow_nan=False).encode(), mtime=0))
    print(result['known'], result['correct'], result['agree'], result['cpu'])


if __name__ == '__main__':
    main()
