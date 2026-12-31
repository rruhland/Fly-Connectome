"""CL1957. Distinguish rest time before reading a new flight from useful lead."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

from . import unassisted_score as audit
from .rally_airtime_trials import ROOT, PLAN, LOCK, paths, source

PAIRS = ROOT/'pairs.json.gz'


def incoming(p, j):
    d = p['placements']['delivered'][j]
    b = d['near_bounce']
    s = audit.audit.separation(p, 'table', b)
    vx, vy, vz = s['velocity']
    return dict(x=b['ball'][0], depth=-b['ball'][1], pace=-vy,
                angle=audit.degrees(audit.atan2(vx, -vy)), rise=vz, spin=s['spin'])


def variety(balls):
    spans = {}
    for k in (*audit.audit.SCALES, 'spin'):
        x = np.array([b['ball'][k] for b in balls])
        if x.ndim == 2:
            x = np.linalg.norm(x, axis=1)
        spans[k] = np.percentile(x, [0, 25, 50, 75, 100]).tolist()
    changes = {k: sum(int(r['change'][k]) for r in balls)
               for k in (*audit.audit.SCALES, 'spin', 'multi', 'repeated')}
    return dict(count=len(balls), spans=spans, changes=changes,
                fallback=sum(s['choice'] not in (0, None) for s in balls))


def measure(p, j, cue, f):
    d, nxt = p['placements']['delivered'][j:j+2]
    hit = d['near_contact']
    assert d['near_landed']
    departure = audit.audit.separation(p, 'learner_racket', hit)
    award = next(e for e in p['events'] if e['kind'] == 'legal_return' and e['side'] == 1
                 and e['time'] > hit['time'])
    when = hit['time']*60
    far = nxt['far_contact']['time']*60
    credit = next(k for k, o in enumerate(p['obs']) if o[0] and k > when)
    first = next(k for k in range(credit, cue+1) if p['obs'][k][1] and p['obs'][k][1][4] < -.85)
    assert abs(credit-60.*award['time']) <= 1.01 and when < credit < far < first <= cue
    return dict(velocity=departure['velocity'], land=award['location'][:2], spin=departure['spin'],
                award=60.*award['time']-when, far=far-when, first=first-when, wait=first-credit,
                sight=cue-first, lead=cue-first+f[2]*60., total=cue+f[2]*60.-when)


def collect(games, record):
    point, j, t = map(record.get, ('point', 'leg', 'tick'))
    p, q = (g['points'][point] for g in games)
    assert p['actions'][:t] == q['actions'][:t] and p['actions'][t] != q['actions'][t]
    assert p['obs'][:t+1] == q['obs'][:t+1]
    assert all(p['placements']['delivered'][j][k] == q['placements']['delivered'][j][k]
               for k in ('far_contact', 'near_bounce', 'target'))
    sides = []
    for g, r in zip(games, record['readings'], strict=True):
        prev, p = g['points'][:point], g['points'][point]
        index = j+1+sum(v['offers'] for v in prev)
        nxt = g['requests'][index]
        cue = nxt['tick']-sum(len(v['obs']) for v in prev)
        f = r['cue']
        assert f == nxt['choice']['f']
        ball = audit.breakdown(g)[index]
        assert ball['ball'] == dict(incoming(p, j+1), multi=ball['change']['multi'])
        sides.append(dict(**measure(p, j, cue, f), reply=ball))
    return dict(study=record['study'], i=record['game'], point=point, j=j, tick=t,
                matched=record['matched_target'], sides=sides)


def deltas(rows):
    keys = ('velocity', 'land', 'award', 'far', 'first', 'wait', 'lead', 'total')
    diff = {k: np.array([np.subtract(b[k], a[k]) for a, b in (r['sides'] for r in rows)]) for k in keys}
    # Separate sign-aligned opportunity from an arbitrary ordering of pairs.
    sign = np.sign(-diff['velocity'][:, 1])
    def summary(x):
        return np.percentile(x, [10, 25, 50, 75, 90], axis=0).tolist()
    oriented = {k: summary(v*sign) for k, v in diff.items() if v.ndim == 1}
    return dict(n=len(rows), matched=sum(r['matched'] for r in rows),
                absolute={k: summary(np.abs(v)) for k, v in diff.items()}, slower=oriented,
                more_recovery=int((diff['first']*sign >= 3.).sum()),
                more_usable=int((diff['lead']*sign >= 3.).sum()),
                together=int(((diff['first']*sign >= 3.) & (diff['lead']*sign >= 0.)).sum()),
                variety=[variety([r['sides'][i]['reply'] for r in rows]) for i in range(2)])


def run():
    from . import reply_contrast as history
    assert source.digest(PLAN) == LOCK and not PAIRS.exists()
    src = history.ROOT/'results.json'
    files = {Path(m.__file__) for m in (history, history.tapes, paths, source, audit, audit.audit)}
    files.update([src, PLAN, Path(__file__), Path(__file__).with_name('rally_airtime_trials.py')])
    raw = json.loads(src.read_text())
    rows, receipts = [], []
    for panel, a, b in (*history.PRACTICE, *history.TEST):
        pair = [history.tapes.read(panel, k, files) for k in (a, b)]
        for k, games in zip((a, b), pair, strict=True):
            balls = [r for g in games for r in audit.breakdown(g) if r['leg']]
            misses = sum(p['reason'] == 'opponent_miss' for g in games for p in g['points'])
            assert len(balls)+misses == sum(g['returns'] for g in games)
            receipts.append(dict(study=panel, role=k, games=len(games), misses=misses, **variety(balls)))
        for r in raw['rows']:
            if r['study'] == panel and r['status'] == 'paired':
                rows.append(collect([z[r['game']] for z in pair], r))
    assert len(rows) == 66
    stats = deltas(rows)
    paths.save(PAIRS, files, counts=dict(Counter(r['status'] for r in raw['rows'])),
               rows=rows, receipts=receipts, stats=stats)
    print(len(rows), stats['slower'], paths.cpu())


if __name__ == '__main__':
    run()
