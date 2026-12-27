"""CL1655. Check the active trials, paired interventions and subsequent flights."""
import gzip
from hashlib import sha256
import json
from math import dist
from pathlib import Path

import numpy as np

from . import return_curve as curve, table_context_score as history
from .return_curve_native import ROOT, MODES, SOURCE, SOURCE_HASH, context, scoring

TRIALS = ROOT/'trials.json.gz'
LIMITS = Path('artifacts/cl1634_late_meeting/trials.json.gz')
ROLES = ('original', *MODES)


def read(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def rapid(v):
    """Consecutive direction changes on the same axis within three 60 Hz reads."""
    active = (v[1:]*v[:-1] < 0) & (abs(v[1:]) > .001) & (abs(v[:-1]) > .001)
    return [int(sum(np.diff(np.flatnonzero(x)) <= 3)) for x in active.T]


def movement(row, first, end):
    u = np.array(row['actions'][first-1:end])[:, :5]
    q = np.array([o[2] for o in row['obs'][first-1:end]])
    assert q.shape == u.shape and q.shape[0] > 4
    metrics = history.motion(u, q)
    metrics.update(command_rapid=rapid(u), encoder_rapid=rapid(np.diff(q, axis=0)))
    return metrics


def arrival(r):
    return r['requests'][1]['tick'] if len(r['requests']) > 1 else len(r['obs'])


def verdict(row):
    events = row['events']
    payload = json.dumps(events, separators=(',', ':'), sort_keys=True, allow_nan=False)
    assert sha256(payload.encode()).hexdigest() == row['verified']
    paid = [e for e in events if e['kind']=='legal_return']
    assert len(paid) >= 2
    assert [e['side'] for e in paid] == [1, -1, 1, -1, 1][:len(paid)]
    hits = [e for e in events if e['kind']=='contact' and e['side']==1]
    exit_event = next((e for e in events if e.get('collider')=='learner_racket'
                       and e['kind']=='separation'), None)
    rival = next((r for r in row['opponent'] if r['leg']==1), None)
    offer = len(paid) >= 4
    touched = offer and any(e['time'] > paid[3]['time'] for e in hits)
    assert len(paid) < 5 or touched
    cue = row['requests'][1] if len(row['requests']) > 1 else None
    return dict(first_hit=bool(hits), first=len(paid)>=3, delivered=offer, hit=touched,
                legal=len(paid)==5, opponent=rival,
                fallback=rival is not None and rival['selected_index'] not in (0, None),
                contact=hits[0]['step'] if hits else None,
                exit=exit_event and exit_event['velocity'],
                opening=paid[2]['location'][:2] if len(paid)>=3 else None,
                reply=paid[3]['location'][:2] if offer else None,
                cue=cue and cue['tick'], forecast=cue and cue['choice']['f'],
                pose=row['obs'][cue['tick']][2] if cue else None,
                reason=events[-1].get('reason'))


def contrast(old, candidate):
    def gap(key):
        return dist(old[key], candidate[key]) if None not in (old[key], candidate[key]) else None
    return dict(gained=candidate['legal'] and not old['legal'],
                lost=old['legal'] and not candidate['legal'],
                gain_from_miss=candidate['legal'] and old['delivered'] and not old['hit'],
                **{key:gap(key) for key in ('opening', 'reply', 'pose', 'exit')})


def match(base, branch, limits):
    """Rebuild both openings using the archived original rates through T+1."""
    x, y = branch
    for r, mode in zip(branch, MODES, strict=True):
        assert r['mode'] == mode
        assert all(r[k] == base[k] for k in ('i','panel','shift','card'))
        assert len(r['actions']) == len(r['obs'])
        assert np.max(abs(np.array(r['actions']))) <= .8
    assert x['handoff']==y['handoff'] and x['fallback']==y['fallback']
    tick = base['requests'][0]['tick']
    t = x['handoff']
    for r in branch:
        assert r['requests'][0]['tick'] == tick
        assert r['actions'][:tick] == base['actions'][:tick]
        assert r['obs'][:tick+1] == base['obs'][:tick+1]
    if x['fallback']:
        for r in branch:
            assert base['actions']==r['actions']
        return
    assert tick+t+1 <= base['requests'][0]['recovery']
    origin = np.array(base['obs'][tick][3])
    commands = np.array(base['actions'][tick:tick+t+1])[:, :5]
    pair, why = curve.movements(commands, t, origin, limits)
    assert why is None and pair is not None
    for r in branch:
        u = np.array(r['actions'][tick:arrival(r)])[:, :5]
        plan = pair[r['mode']]
        np.testing.assert_allclose(pair['excursion'], r['excursion'], rtol=0, atol=1.e-12)
        np.testing.assert_allclose(u[:len(plan)], plan[:len(u)], rtol=0, atol=1.e-12)
        assert not u[len(plan):].any()
    join = tick+t+1
    end = min(map(arrival, branch))
    assert x['actions'][join:end] == y['actions'][join:end]
    for k in (join-3,join):
        np.testing.assert_allclose(x['obs'][k][3], y['obs'][k][3], rtol=0, atol=1.e-10)


def compare(base, branch, limits):
    match(base, branch, limits)
    start = base['requests'][0]['tick']
    stop = min(map(arrival, (base, *branch)))
    scores = {}
    for mode, row in zip(ROLES, (base, *branch), strict=True):
        s = verdict(row)
        s.update(first_change=scoring.first_difference(base['actions'], row['actions']),
                 motion=movement(row, start, stop))
        if scores:
            s.update(vs_original=contrast(scores['original'],s))
        scores[mode] = s
    scores['coupled']['vs_detached'] = contrast(scores['detached'], scores['coupled'])
    x = branch[0]
    return dict(uid=base['card']['id'], shift=base['shift'], panel=base['panel'],
                cue=start, clock=x['handoff'], common_end=stop, projection=x['excursion'],
                fallback=x['fallback'], scores=scores)


def summarize(rows, role):
    selected = [b['scores'][role] for b in rows]
    motions = [s['motion'] for s in selected]
    averages = {k:np.mean([m[k] for m in motions], axis=0).tolist() for k in motions[0]}
    totals = {k:sum(s[k] for s in selected) for k in (
        'first_hit', 'first', 'delivered', 'hit', 'legal', 'fallback')}
    totals['motion'] = {k:float(np.sum(v)) for k,v in averages.items() if k != 'peak_speed'}
    totals['mean_by_axis'] = averages
    totals['both'] = [r['uid'] for r,b in zip(rows[::2], rows[1::2])
                      if r['scores'][role]['legal'] and b['scores'][role]['legal']]
    for key in ('vs_original','vs_detached'):
        if key not in selected[0]:
            continue
        changes = [s[key] for s in selected]
        delta = {k:sum(s[k] for s in changes) for k in ('gained','lost','gain_from_miss')}
        for k in ('opening','reply','pose','exit'):
            data = [s[k] for s in changes if s[k] is not None]
            delta[k] = dict(n=len(data), changed=sum(v>1.e-10 for v in data),
                            median=float(np.median(data)) if data else None,
                            peak=max(data, default=None))
        totals[key] = delta
    return totals


def report():
    assert scoring.digest(ROOT/'PROTOCOL.md') == curve.LOCK
    assert scoring.digest(SOURCE) == SOURCE_HASH
    arch, run = read(SOURCE), read(TRIALS)
    for source in (arch,run):
        assert all(scoring.digest(k)==v for k,v in source['pins'].items())
    old, new = arch['rows'], run['rows']
    limits = np.array(read(LIMITS)['limits'])
    assert len(new) <= 2*len(old) == 24
    rows = [compare(old[i], new[2*i:2*i+2], limits) for i in range(len(new)//2)]
    for j in range(0, len(new)-3, 4):
        for a,b in zip(new[j:j+2], new[j+2:j+4], strict=True):
            assert a['card']['id'] == b['card']['id']
            assert a['shift'] == 0 and b['shift'] == 6
            assert a['card']['reply_seed'] != b['card']['reply_seed']
            n = min(arrival(a), arrival(b))
            assert a['actions'][:n] == b['actions'][:n]
            assert a['obs'][a['requests'][0]['tick']] == b['obs'][b['requests'][0]['tick']]
    total = {k:summarize(rows,k) for k in ROLES}
    orig, joint, tail = (total[k] for k in ROLES)
    paired = sorted(set(joint['both']) - set(tail['both']) - set(orig['both']))
    advance = (len(new)==24 and joint['first']==12 and joint['vs_original']['lost']==0
               and len(paired)>=2 and joint['motion']['encoder_rapid']<=orig['motion']['encoder_rapid'])
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p)
            for p in (TRIALS, SOURCE, LIMITS, Path(__file__), Path(history.__file__))}
    return dict(pins=pins, active_cpu=run['cpu'], completed=len(new), rows=rows, total=total,
                paired_gains=paired, advance=advance)


if __name__ == '__main__':
    result = report()
    with (ROOT/'results.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(result['completed'], result['paired_gains'], result['advance'])
