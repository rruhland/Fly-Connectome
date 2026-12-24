"""CL933. Score like-for-like pre-contact movement on matching incoming shots."""
from collections import defaultdict
from pathlib import Path
from time import process_time

import numpy as np

from . import pace_credit as paired
from .pace_credit import proof, train, digest, ROLES, _write

ROOT = Path('artifacts/cl933_measured_approach')


def movement(p, lo, stop):
    assert 3 <= lo and lo+4 < stop <= len(p['obs'])
    q = np.array([o[2][:5] for o in p['obs'][lo-3:stop]])
    v = np.diff(q, axis=0)*60.
    jerk = np.diff(v, n=2, axis=0)*3600.
    turns = (v[1:]*v[:-1] < 0.) & (np.minimum(abs(v[1:]), abs(v[:-1])) > .06)
    u = np.array(p['actions'][lo-3:stop-1])[:, :5]
    return dict(travel=float(np.linalg.norm(v, axis=1).sum()/60),
        peak=float(np.linalg.norm(v, axis=1).max()),
        jerk=float(np.linalg.norm(jerk, axis=1).max()),
        ratio=float(np.linalg.norm(jerk)/np.linalg.norm(v)), turns=int(turns.sum()),
        variation=float(abs(np.diff(u, axis=0)).sum()), energy=float((np.diff(u, n=2, axis=0)**2).sum()))


def measure(g, other, row):
    assert row['matched'] and row['leg'] == 1
    pts = [x['points'][row['point']] for x in (g, other)]
    shots = [p['placements']['delivered'][1] for p in pts]
    assert shots[0]['near_bounce'] == shots[1]['near_bounce']
    def end(p, shot, game):
        prior = sum(len(x['obs']) for x in game['points'][:row['point']])
        cue = game['requests'][1]['tick']-prior
        contact = shot['near_contact']
        return min(len(p['obs']), contact['step'] if contact else cue+46)
    stop = min(end(p, shot, game) for p, shot, game in zip(pts, shots, (g, other), strict=True))
    a, b = [movement(p, row['tick'], stop) for p in pts]
    return dict(i=g['points'][0]['card']['id'], length=stop-row['tick'], carry=a, original=b)


def aggregate(rows):
    result = {}
    for k in rows[0]['carry']:
        a, b = (np.array([r[role][k] for r in rows]) for role in ('carry', 'original'))
        result[k] = dict(carry=float(a.mean()), original=float(b.mean()),
                         median_change=float(np.median(a-b)), lower=int((a < b).sum()), higher=int((a > b).sum()))
    return result


def groups(games):
    counts = defaultdict(lambda: dict(offers=0, contacts=0, legal=0))
    for g in games:
        records = iter(g['requests'])
        for p in g['points']:
            for j, d in enumerate(p['placements']['delivered']):
                f = next(records)['choice']['f']
                name = 'opening' if not j else 'high' if f[1] > 1.25 else (
                    'low' if f[1] < 1. and f[5] < -.7 else 'other')
                s = counts[name]
                s['offers'] += 1
                s['contacts'] += int(d['near_contact'] is not None)
                s['legal'] += int(d['near_landed'])
        assert next(records, None) is None
    return dict(counts)


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path(paired.__file__)}
    games = {k: train.load(proof.play(i), files)['games'] for i, k in enumerate(ROLES)}
    credit = train.load(paired.ROOT/'results.json.gz', files)['credit']['original']
    rows = [measure(g, other, r) for g, other, r in zip(games['carry'], games['original'],
            credit['rows'], strict=True) if not r['same']]
    assert len(rows) == 23
    summary = aggregate(rows)
    print(summary)
    _write(ROOT/'results.json', dict(summary=summary, rows=rows, groups={k: groups(g) for k, g in games.items()},
          cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
