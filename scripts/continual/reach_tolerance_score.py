"""CL1920. Reissue the public controllers and compare matched physical replies."""
import json
from pathlib import Path
import sys

import numpy as np

from . import reach_tolerance_panel as task, reach_tolerance as policy
from .reach_tolerance_panel import ROOT, cpu, pins, digest, read

OUT = ROOT/'results.json'
ROLES = (*task.ROLES, 'adaptive', 'small', 'large')
RADII = dict(adaptive=.05, small=.035, large=.065)


def events(trial, kind, side):
    return [e for e in trial['events'] if e['kind'] == kind and e.get('side') == side]


def leave(r):
    return next((np.asarray(e['velocity']) for e in r['events']
                 if e['kind'] == 'separation' and e['collider'] == 'learner_racket'), None)


def score(r, prior, start):
    credits = events(r, 'legal_return', 1)
    assert r['award'] == (len(credits) == 2)
    hits = events(r, 'contact', 1)
    c = hits[0] if hits else None
    radius = float(np.linalg.norm(np.subtract(c['location'], c['racket']))*1000) if c else None
    fault = next((e['reason'] for e in r['events'] if e['kind'] == 'point'), None)
    a, b = leave(prior), leave(r)
    angle = None
    if a is not None and b is not None:
        cosine = a@b/(np.linalg.norm(a)*np.linalg.norm(b))
        angle = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
    return dict(win=r['award'], fault=fault, hit=c['step']-start if c else None,
                radius_mm=radius, angle=angle, exit=b.tolist() if b is not None else None,
                inside=bool(radius is not None and radius <= 50 and r['award']))


def reissue(build, r, role):
    start = r['obs'][0]
    player = build(np.asarray(start[3]), start[1], 'adaptive' if role in RADII else role,
                   RADII.get(role, policy.RADIUS))
    for k, ((_, x, q, ref), u) in enumerate(zip(r['obs'], r['actions'], strict=True)):
        action = player.command(x, np.asarray(q), np.asarray(ref))
        assert np.array_equal(action, u) and abs(action).max() <= .8, (role, k, action, u)
    assert (player.choice.read, player.choice.branch) == (r['read'], r['branch'])
    return player


def incoming_diff(r, base):
    # The same flight can differ at machine precision across later joint actions.
    peak = 0.
    for kind in ('contact', 'legal_return'):
        for actual, expected in zip(events(r, kind, -1), events(base, kind, -1), strict=True):
            assert actual.keys() == expected.keys()
            for name, x in actual.items():
                if isinstance(x, (int, str)):
                    assert x == expected[name]
                else:
                    peak = max(peak, float(np.max(np.abs(np.subtract(x, expected[name])))))
    assert peak < 1.e-9, peak
    return peak


def verify(row, build, held):
    trials = row['trials']
    base = trials['unchanged']
    timing, full = trials.get('timing', base), trials.get('full', base)
    assert (timing['dx'], timing['first']) == (full['dx'], full['first'])
    original, changed = row['request']
    width = row['mm']
    assert np.allclose(np.subtract(changed, original),
                       [-np.sign(original[0])*width/1000,
                        np.sign(width)*.010 if abs(width) == 8 else 0., 0.,
                        np.sign(width)*.050 if abs(width) == 8 else 0.], atol=1.e-12)
    delivery = events(base, 'legal_return', -1)
    results = {}
    peak = 0.
    issued = 0
    record = None
    for role in ROLES:
        pick = policy.choose(timing['dx'], RADII[role]) if role in RADII else role
        r = trials.get(pick, base)
        peak = max(peak, incoming_diff(r, base))
        assert (base['read'], base['branch']) == (r['read'], r['branch'])
        if 'stop' in r and r['stop'] is not None:
            assert all(x is None for _, x, *_ in r['obs'][r['stop']-row['start']:])
        actor = reissue(build, r, role)
        issued += len(r['actions'])
        if role != 'unchanged':
            if width:
                assert actor.dx == timing['dx'] and actor.first == timing['first']
            else:
                assert actor.dx in (None, 0.)
        if role in RADII and actor.first is not None:
            assert pick == actor.servo.mode or not width
        if role == 'adaptive':
            record = actor
        prior = held[row['i'], bool(r['branch']), 0]
        results[role] = score(r, prior, row['start'])
    old = held[row['i'], row['alt'], 0]
    ball, shift = None, None
    if delivery:
        ball = delivery[0]['ball']
        shift = float(np.linalg.norm(np.subtract(ball[:2], events(old, 'legal_return', -1)[0]['ball'][:2]))*1000)
    final = next((z for z in reversed(record.servo.log)
                  if results['adaptive']['hit'] is None or z[0] <= results['adaptive']['hit']), None)
    key = [np.round(e['ball']+e['velocity']+e['spin'], 8).tolist() for e in delivery]
    return dict(i=row['i'], alt=row['alt'], mm=width, reserved=width in task.CHANGES,
                branch=base['branch'], legal=bool(delivery), ball=ball, incoming_diff=peak, key=key, shift_mm=shift,
                first=timing['first'], dx=timing['dx'], selected=policy.choose(timing['dx']),
                phase=final[2] if final else 0., issued=issued, results=results)


def tally(rows):
    counts = dict(offers=len(rows), legal=sum(r['legal'] for r in rows))
    legal = [r for r in rows if r['legal']]
    for role in ROLES:
        outcomes = [r['results'][role] for r in legal]
        matches = [(r['results']['unchanged']['win'], r['results'][role]['win']) for r in legal]
        counts[role] = dict(wins=sum(b for _, b in matches),
                            saved=sum(b and not a for a, b in matches),
                            lost=sum(a and not b for a, b in matches),
                            hits=sum(v['hit'] is not None for v in outcomes),
                            inner=sum(v['inside'] for v in outcomes))
    counts['either'] = sum(r['results']['full']['win'] or r['results']['timing']['win'] for r in legal)
    return counts


def groups(rows):
    reserved = [r for r in rows if r['reserved']]
    known = [r for r in rows if not r['reserved']]
    seen = {json.dumps(r['key']) for r in known}
    distinct = []
    for r in reserved:
        signature = json.dumps(r['key'])
        if r['legal'] and signature not in seen:
            distinct.append(r)
            seen.add(signature)
    sets = dict(original=[r for r in known if not r['mm']], changed=[r for r in known if r['mm']],
                reserved=reserved, distinct=distinct, mixed=[r for r in reserved if abs(r['mm']) == 8])
    for i in (2, 4, 8):
        sets[f'start_{i}'] = [r for r in reserved if r['i'] == i]
    for n, center in [('close', 0), ('outward', -15), ('inward', 20)]:
        sets[n] = [r for r in reserved if abs(center-r['mm']) <= 1.]
    return {k: tally(v) for k, v in sets.items()}


def audit(paths):
    files = {Path(__file__), *paths}
    _, build, held = task.teach(files)
    rows, totals = [], []
    for path in paths:
        data = read(path)
        assert all(digest(k) == h for k, h in data['pins'].items())
        totals.append(data['total'])
        rows.extend(verify(r, build, held) for r in data['rows'])
    return dict(rows=rows, scores=groups(rows), reissued=sum(r['issued'] for r in rows),
                panel_cpu=totals, pins=pins(files))


def main():
    paths = [ROOT/f'panel_{i}.json.gz' for i in (4, 8, 2)]
    result = audit(paths)
    assert len(result['rows']) == 62
    result['scoring_cpu'] = cpu()
    with OUT.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    for name, s in result['scores'].items():
        print(name, s['legal'], [s[k]['wins'] for k in ROLES], s['either'])
    print(result['reissued'], result['scoring_cpu'])


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
