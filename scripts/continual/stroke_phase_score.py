"""CL1935. Check public reissuance and evaluate paired legal and motion changes."""
import json
from pathlib import Path
import sys

import numpy as np

from . import stroke_phase_native as native
from .stroke_phase_native import policy, ROOT, read, digest, pins, cpu
from . import rally_reuse_score as metrics
from .rally_reuse_screen import HISTORY

REPORT = ROOT/'results.json'


def verify(panel, data, model, bank, files):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import stroke_attribution as original
    path = native.TRAIN if panel == 909 else HISTORY[panel]
    files.update((path, Path(metrics.__file__), Path(__file__)))
    assert all(digest(f) == h for f, h in data['pins'].items())
    files.update(map(Path, data['pins']))
    arm, shift = body.Arm(), np.load(native.SHIFT)['shift']
    limits, weights = map(np.asarray, (data['limits'], data['weights']))
    games = read(path)['games']
    if panel == 909:
        np.testing.assert_array_equal(weights, policy.TRACK.practice(games).weights())
    rows = data['rows']
    assert native.counts(rows) == data['summary']
    assert [(r['i'], r['j']) for r in rows] == [(i, j) for i, g in enumerate(games)
                                                for j in range(1, len(g['requests']))]
    for r in rows:
        g = games[r['i']]
        p, = g['points']
        req = g['requests'][r['j']]
        t, n = r['at'], r['verified']
        assert req['tick'] == t and r['uid'] == p['card']['id']
        obs = p['obs'][t:t+n]
        f, clock, tape = native.rebuild(original, bank, req, np.asarray(obs[0][3]), limits)
        assert clock == r['clock'] and f.tolist() == r['early']
        np.testing.assert_array_equal(tape, r['base'])
        np.testing.assert_array_equal(tape[:n], np.asarray(p['actions'][t:t+n])[:, :5])
        truth = p['placements']['delivered'][r['j']]
        assert r['wins'][0][0] == truth['near_landed']
        assert r['hits'][0][0] == (truth['near_contact'] is not None)
        m = r['measured']
        np.testing.assert_allclose(r['q'][0][:m], [x[2] for x in obs[:m]], atol=1.e-10, rtol=0.)
        row, choices, detail, _ = native.query(arm, shift, weights, limits, tape, f, clock, obs, model)
        assert (row, choices, detail) == (r['obs'], r['choices'], r['detail'])
        count = 1 if row is None else len(policy.STEPS)
        assert np.shape(r['hits']) == np.shape(r['wins']) == (3, count)
        assert not np.any(np.asarray(r['wins']) & ~np.asarray(r['hits']))
        assert len(r['q']) == len(r['exit']) == len(r['approach']) == count
        if row is not None:
            k = row['k']
            assert 4 < k < m
            prefix = native.query(arm, shift, weights, limits, tape, f, clock, obs[:k+1], model)
            assert prefix[:3] == (row, choices, detail)
            for j, d in enumerate(policy.STEPS):
                u = policy.shift_tape(tape, k, clock, d)
                assert np.array_equal(u[:k], tape[:k]) and abs(u).max() <= .8
                assert r['q'][j][:k+1] == r['q'][0][:k+1]


def quantiles(a):
    return np.percentile(a, [50, 95, 100], axis=0).tolist() if len(a) else []


def movement(rows, selected):
    points = []
    peak = np.zeros(2)
    for r, j in zip(rows, selected, strict=True):
        n = min(len(r['base']), *map(len, r['q']))
        tape = np.asarray(r['base'])
        if j:
            tape = policy.shift_tape(tape, r['obs']['k'], r['clock'], policy.STEPS[j])
        u, q = tape[:n-1], r['q'][j][:n]
        points.append(dict(actions=u, obs=[[None, None, x] for x in q]))
        peak = np.maximum(peak, [abs(u).max(), 60.*abs(np.diff(q, axis=0)).max()])
    report = metrics.motion([dict(points=points)])
    for k, v in zip(('issued', 'measured'), peak, strict=True):
        report[k].update(peak=float(v), rapid_total=sum(report[k]['rapid']))
    return report


def opportunities(rows):
    failed = [r for r in rows if not r['wins'][0][0]]
    active = [r for r in failed if r['obs']]
    no_hit = [r for r in active if not r['hits'][0][0]]
    changed = [r for r in active if any(r['wins'][0])]
    closest = []
    for r in no_hit:
        a = np.asarray(r['approach'], float)
        distances = 1000*np.linalg.norm(a[:, 1:4]-a[:, 4:7], axis=1)
        closest.append([distances[0], distances.min(), distances[0]-distances.min()])
    return dict(misses=len(failed), eligible=len(active), no_hit=len(no_hit),
                added_hit=sum(any(r['hits'][0]) for r in no_hit), closest_mm=quantiles(closest),
                available=len(changed), stable=sum(np.asarray(r['wins']).all(0).any().item() for r in changed),
                lost_some=sum(r['wins'][0][0] and not all(r['wins'][0]) for r in rows),
                all_choices=sum(3*len(r['q']) for r in rows),
                examples=[dict(i=r['i'], j=r['j'], delay=r['obs']['delay'], progress=r['obs']['progress'],
                               available=[i for i, y in enumerate(r['wins'][0]) if y],
                               stable=np.flatnonzero(np.asarray(r['wins']).all(0)).tolist(),
                               choices=r['choices']) for r in changed])


def grade(rows, selected):
    changes, exits = [], []
    for r, j in zip(rows, selected, strict=True):
        if not j:
            continue
        a, b = (np.asarray(r['approach'][i], float) for i in (0, j))
        if a[0] > 0 and b[0] > 0:
            changes.append([1000*np.linalg.norm(b[4:7]-a[4:7]), 60*abs(a[0]-b[0])])
        if all(r['hits'][0][i] and r['exit'][i][1] == 1 for i in (0, j)):
            x, y = (np.asarray(r['exit'][i], float) for i in (0, j))
            exits.append([np.linalg.norm(y[2:5]-x[2:5]), 1000*abs(y[8]-x[8])])

    def outcomes(field, ids):
        return np.asarray([[v[j] for v in r[field]] for r, j in zip(rows, ids, strict=True)])
    baseline = outcomes('wins', [0]*len(rows))
    wins, hits = outcomes('wins', selected), outcomes('hits', selected)
    return dict(changes=sum(bool(v) for v in selected), hits=hits.sum(0).tolist(), wins=wins.sum(0).tolist(),
                gained=(wins & ~baseline).sum(0).tolist(), lost=(baseline & ~wins).sum(0).tolist(),
                stable=int(wins.all(1).sum()), stable_gains=int((wins.all(1) & ~baseline.all(1)).sum()),
                stable_losses=int((baseline.all(1) & ~wins.all(1)).sum()),
                all_heights_rescue=int((wins.all(1) & ~baseline[:, 0]).sum()),
                approach_mm_ticks=quantiles(changes), common_exits=len(exits),
                exit_velocity_radius_mm=quantiles(exits), motion=movement(rows, selected))


def score(rows):
    eligible = [r for r in rows if r['obs']]
    variants = {f'{d:+g}': [i if r['obs'] else 0 for r in rows] for i, d in enumerate(policy.STEPS) if i}
    variants['base'] = [0]*len(rows)
    for role in rows[0]['choices']:
        variants[role] = [r['choices'][role] for r in rows]
    return dict(**native.counts(rows), opportunity=opportunities(rows),
                active_us=quantiles([r['control_us'] for r in eligible]),
                lead_ticks=quantiles([r['clock']-r['obs']['k'] for r in eligible]),
                performance={key: grade(rows, ids) for key, ids in variants.items()})


def run():
    from . import stroke_attribution as original
    files, results = set(), {}
    bank, excluded, _ = original.prior.training(files)
    seen, model = set(excluded), None
    for panel in (909, 914, 1102):
        target = ROOT/f'panel_{panel}.json.gz'
        files.add(target)
        data = read(target)
        verify(panel, data, model, bank, files)
        rows = data['rows']
        ids = {r['uid'] for r in rows}
        assert seen.isdisjoint(ids)
        seen |= ids
        results[str(panel)] = score(rows)
        if panel == 909:
            model, weights = policy.Model(rows), data['weights']
        else:
            assert data['weights'] == weights
        print(panel, data['summary'], results[str(panel)]['opportunity'])
        if panel == 914 and max(v[0] for v in data['summary']['roles'].values()) <= data['summary']['ordinary']:
            assert not (ROOT/'panel_1102.json.gz').exists()
            break
    report = dict(panels=results, pins=pins(files), native_so_far=data['cpu'], cpu=cpu())
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
