"""CL1879. Causal reconstruction and scoring of isolated nominal replies."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import radial_reach as policy
from .radial_reach import ROLES, K, OUT, REPORT
from .return_opportunity_score import movement, early, record
from .rally_reuse_screen import read, pins, digest


def validate(r):
    n, m = len(r['tapes']), len(r['raw_tapes'])
    changed = len(set(r['wins'][0])) > 1
    assert np.shape(r['wins']) == np.shape(r['hits']) == (9 if changed else 3, n)
    assert not np.any(np.asarray(r['wins']) & ~np.asarray(r['hits']))
    if changed:
        assert np.shape(r['raw_wins']) == (9, m)
        assert r['raw_wins'][0][0] == r['raw_base']
    else:
        assert not r['raw_wins']
    assert r['steps'] == [len(v) for v in r['q']]
    assert len(r['q']) == len(r['exit']) == len(r['approach']) == n
    for q in r['q']:
        assert q[:K+1] == r['q'][0][:K+1]
        assert [v[0] for v in q[:K+1]] == r['pan']
    return 1+(9*(n+m) if changed else 3*n)


def verify(data, files):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import radial_reach_native as native
    assert all(digest(k) == v for k, v in data['pins'].items())
    assert data['heights'] == list(native.HEIGHTS)
    files.update(map(Path, data['pins']))
    files.update((OUT, Path(__file__), Path('scripts/continual/return_opportunity_score.py'),
                  Path('scripts/continual/rally_reuse_score.py')))
    limits = np.array(data['limits'])
    total = 0
    source = native.inputs(files)
    for i, (r, entry) in enumerate(zip(data['rows'], native.proposals(source, limits, body.Arm()))):
        meta, (batch, _), old, _ = entry
        assert meta == {k: r[k] for k in meta}
        total += validate(r)
        for key in ('hits', 'wins'):
            np.testing.assert_array_equal(np.asarray(r[key])[:3, 0],
                                          np.asarray(old[key])[:3, old['index']['grid_base']])
        for u in batch:
            refs = policy.optical.blade.tracking.references(np.array(r['origin']), u, limits)
            counts = refs[1:]/policy.grid.PERIOD
            np.testing.assert_allclose(counts, np.rint(counts), atol=1.e-9, rtol=0.)
        if i == 11:
            assert data['pilot']['checks'] == total
    assert total == data['checks'] and len(data['rows']) <= len(source[0])


def durable(r, role):
    """One named arm across resolutions, allowing its own encoder prefix."""
    if r['wins'][0][0] or r['raw_base'] or not r['raw_wins']:
        return False
    return all(len(r[p+'wins']) == 9 and all(w[r[p+'index'][role]] for w in r[p+'wins'])
               for p in ('', 'raw_'))


def compare(rows, role, other):
    by_game = Counter()
    gains, losses = [], []
    for r in rows:
        u, v = (r['index'][k] for k in (role, other))
        delta = int(r['wins'][0][u])-int(r['wins'][0][v])
        by_game[r['key']] += delta
        if delta:
            (gains if delta > 0 else losses).append(record(r))
    net = len(gains)-len(losses)
    return dict(changed=sum(r['index'][role] != r['index'][other] for r in rows),
                gains=gains, displaced=losses, net=net, omit_best=net-max(0, *by_game.values()))


def performance(rows, role, motion=False):
    w = np.asarray([[s[r['index'][role]] for s in r['wins'][:3]] for r in rows])
    out = dict(heights=w.sum(0).tolist(), stable=int(w.all(1).sum()),
               first=int(w[list(early(rows, 1)), 0].sum()),
               first_five=int(w[list(early(rows, 5)), 0].sum()),
               contacts=sum(r['hits'][0][r['index'][role]] for r in rows),
               durable=[record(r) for r in rows if durable(r, role)],
               base=compare(rows, role, 'base'))
    if motion:
        out['motion'] = movement(rows, role)
    return out


def effects(r):
    alternatives = {}
    for role in ROLES:
        i = r['index'][role]
        u, q = np.asarray(r['tapes'][i]), np.asarray(r['q'][i])
        e = r['exit'][i]
        hit = r['hits'][0][i]
        p = r['approach'][i]
        delta = np.flatnonzero(np.any(u != r['tapes'][0], axis=1))
        alternatives[role] = dict(
            first_change=int(delta[0]) if len(delta) else None, hit=hit,
            legal=r['wins'][0][i], forward=e[3] if hit else None,
            radius_mm=1000.*e[8] if hit else None,
            position_mm=[1000.*a for a in p[4:7]],
            time_ms=1000.*p[0], gap_mm=1000.*(p[1]-p[4]),
            nominal_shift_count=sum(w[i] for w in r['wins']),
            unrounded_shift_count=sum(w[r['raw_index'][role]] for w in r['raw_wins']) if r['raw_wins'] else None)
    return alternatives


def errors(rows):
    samples = []
    for r in rows:
        d = r['details']
        if 'time' not in d:
            continue
        i = int(d['time'])
        # Grading only. Interpolation can straddle a contact.
        q = np.asarray(r['q'][0])
        if i+1 >= len(q):
            continue
        a = d['time']-i
        actual = d['pose'][0]-((1.-a)*q[i, 0]+a*q[i+1, 0])
        samples.append(dict(key=record(r), n=d['previous'], actual=float(actual), estimates=d['lag']))
    out = {}
    for window, n in (('first', 1), ('five', 5), ('all', len(rows))):
        sub = [s for s in samples if s['n'] < n]
        out[window] = dict(n=len(sub), mean_absolute_rad={
            k: float(np.mean([abs(s['estimates'][k]-s['actual']) for s in sub]))
            for k in policy.SPEEDS} if sub else {})
    return dict(windows=out, samples=samples)


def main():
    from .radial_reach_native import cpu
    files = set()
    data = read(OUT)
    verify(data, files)
    rows = data['rows']
    full = {role: performance(rows, role, True) for role in ROLES}
    changed = [r for r in rows if len(r['tapes']) > 1]
    panels = {p: {k: performance([r for r in rows if r['panel'] == p], k) for k in ROLES}
              for p in {r['panel'] for r in rows}}
    ceiling = [record(r) for r in changed if any(durable(r, k) for k in ROLES)]
    out = dict(n=len(rows), checks=data['checks'], pilot=data['pilot'], native_cpu=data['cpu'],
               first=len(list(early(rows, 1))), five=len(list(early(rows, 5))),
               overall=full, panels=panels, durable_any=ceiling,
               carry_vs={k: compare(rows, 'carry', k) for k in ROLES},
               changes={record(r): effects(r) for r in changed}, speed=errors(rows),
               pins=pins(files), cpu=cpu())
    with REPORT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print('complete', cpu())


if __name__ == '__main__':
    main()
