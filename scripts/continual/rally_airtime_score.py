"""CL1957. Independent public reissue, direction, paired awards and movement."""
from pathlib import Path
import json

import numpy as np

from . import rally_airtime_fit as fit, rally_reuse_score as score
from .rally_airtime_fit import ROOT, TRIALS, FIT, trial, paths, source, control

REPORT = ROOT/'screen.json'


def quantiles(values):
    return np.percentile(values, [10, 25, 50, 75, 90], axis=0).tolist() if len(values) else []


def awards(branch):
    return np.array([v['win'] for v in branch['grades']], dtype=bool)


def estimate(grade):
    """Crude flight to y=1.45 after 6% loss of forward speed on the table."""
    vx, vy, vz, x, y, z = grade['exit'][2:8]
    landing = grade['landing'][1]
    distance = (landing-y)+(1.45-landing)/.94
    return 60./.52*(-np.log(max(.1, 1.-.52*distance/vy)))


def rate(rows, action):
    games = []
    steps = 0
    for r in rows:
        src = r['branches']
        b = src[action(r)]
        k = min(r['checked'], *(len(v['q'])-1 for v in src.values()))
        u, q = b['tape'][:k], b['q'][:k+1]
        steps += len(u)
        games.append(dict(points=[dict(actions=u, obs=[[None, None, x] for x in q])]))
    result = score.motion(games)
    assert result['measured']['ticks'] == result['issued']['ticks'] == steps
    return result


def summary(rows, action, direction):
    a = [x['branches']['base'] for x in rows]
    b = [x['branches'][action(x)] for x in rows]
    aw, bw = (np.array([awards(v) for v in group]) for group in (a, b))
    old, new = ([v['grades'][0] for v in group] for group in (a, b))
    shared = [(r, s) for r, s in zip(old, new) if r['hit'] and s['hit']]
    won = [(r, s) for r, s in shared if r['win'] and s['win']]
    dv = np.array([np.subtract(s['exit'][2:5], r['exit'][2:5]) for r, s in shared])
    dl = np.array([np.subtract(s['landing'][:2], r['landing'][:2]) for r, s in won])
    dt = np.array([estimate(s)-estimate(r) for r, s in won])
    d = np.asarray(direction)
    projection = dv@d/max(1.e-9, np.linalg.norm(d))
    changed = [u['tape'] != v['tape'] for u, v in zip(a, b)]
    return dict(count=len(rows), touched=sum(g['hit'] for g in new), changed=sum(changed),
                legal=bw.sum(0).tolist(), stable=int(bw.all(1).sum()),
                saved=(bw & ~aw).sum(0).tolist(), lost=(~bw & aw).sum(0).tolist(),
                robust_saved=int((bw.all(1) & ~aw.all(1)).sum()),
                robust_lost=int((~bw.all(1) & aw.all(1)).sum()),
                shared=len(shared), won=len(won), projected=quantiles(projection),
                intended=int((projection > 0).sum()), velocity=quantiles(dv),
                slower=int((dv[:, 1] < 0).sum()), higher=int((dv[:, 2] > 0).sum()),
                both=int(((dv[:, 1] < 0) & (dv[:, 2] > 0)).sum()),
                land=quantiles(dl), clock=quantiles(dt), motion=rate(rows, action))


def verify(rows, limits, games, arm, shift, bank):
    totals = [0, 0]
    for r in rows:
        i, j, t = r['i'], r['j'], r['at']
        p, = games[i]['points']
        r0 = games[i]['requests'][j]
        ref, f = np.array(p['obs'][t][3][:5]), np.array(r0['choice']['f'])
        assert t == r0['tick'] and p['card']['id'] == r['uid']
        assert r['revision'] == r0['revision']
        np.testing.assert_array_equal(ref, r['ref'])
        np.testing.assert_array_equal(f, r['f'])
        clock, tapes = trial.commands(arm, shift, bank, limits, ref, f, r0['revision'])
        assert clock == r['clock']
        motor = fit.adjust(arm, shift, bank, f, ref, limits)
        for k, v in r['branches'].items():
            expected = (tapes[list(control.SHIFTS).index(k)] if k in control.SHIFTS else
                        fit.write(motor, tapes[0], limits[0], fit.SIZES[k]))
            np.testing.assert_array_equal(expected, v['tape'])
            assert np.array_equal(expected[:4], tapes[0][:4]) and np.max(abs(expected)) <= .8
            totals[1] += len(v['grades'])
        base = r['branches']['base']
        n = r['checked']
        totals[0] += n
        np.testing.assert_array_equal(tapes[0, :n], np.array(p['actions'][t:t+n])[:, :5])
        n = min(n, len(base['q']))
        np.testing.assert_allclose(base['q'][:n], [o[2][:5] for o in p['obs'][t:t+n]], atol=1.e-8, rtol=0.)
        d = p['placements']['delivered'][j]
        g = base['grades'][0]
        assert g['hit'] == bool(d['near_contact']) and g['win'] == d['near_landed']
        if g['hit']:
            e = next(e for e in p['events'] if e['kind'] == 'separation' and
                     e.get('collider') == 'learner_racket' and e['time'] > d['near_contact']['time'])
            np.testing.assert_allclose(e['velocity'], g['exit'][2:5], atol=1.e-7, rtol=0.)
    return totals


def clean(v):
    return (not sum(v['lost']) and v['intended'] >= .7*v['shared'] and
            v['projected'][2] >= .05 and v['clock'][2] > 0.)


def review(rows):
    measures = {}
    directions = dict(control.SHIFTS, **{k: (0., -1., 1.) for k in fit.SIZES})
    for label, j in [('opening', 0), ('next', 1)]:
        subset = [r for r in rows if r['j'] == j]
        measures[label] = {k: summary(subset, lambda r: k, directions[k]) for k in subset[0]['branches']}
    candidates = [k for k, v in measures['opening'].items() if clean(v)]
    top = max(candidates, key=lambda k: measures['opening'][k]['clock'][2]) if candidates else None
    return dict(measures=measures, passed=candidates, top=top)


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not REPORT.exists()
    old, new = map(source.read, (TRIALS, FIT))
    files = {TRIALS, FIT, Path(__file__), Path(score.__file__)}
    for d in (old, new):
        assert all(source.digest(k) == v for k, v in d['pins'].items())
        files.update(map(Path, d['pins']))
    rows = old['rows']
    for r, t in zip(rows, new['rows'], strict=True):
        assert (r['i'], r['j']) == (t['i'], t['j'])
        r['branches'].update(t['branches'])
    totals = verify(rows, np.array(old['limits']), source.read(source.PRACTICE)['games'],
                    body.Arm(), np.load(paths.SHIFT)['shift'], (*source.bank(), None))
    assert totals[1] == old['checked']+new['checked']
    results = review(rows)
    results.update(verified=totals, pins=source.pins(files), cpu=paths.cpu())
    REPORT.write_text(json.dumps(results, allow_nan=False, indent=2)+'\n')
    print(results['passed'], results['top'], totals, results['cpu'])


if __name__ == '__main__':
    run()
