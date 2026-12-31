"""CL1940. Audit decisions using only public history and compare immediate awards."""
from pathlib import Path
from collections import Counter
import json
import numpy as np

from . import posture_reserve_panel as panel
from .posture_reserve_panel import ROOT, native, prior, policy, digest, pins
from . import rally_reuse_score as metrics
from .rally_reuse_screen import read, HISTORY

REPORT = ROOT/'results.json'


def verify(data, files):
    assert digest(panel.PLAN) == panel.LOCK
    assert digest(native.PLAN) == native.LOCK
    for item in (data, read(native.PILOT), read(prior.EXTRA)):
        assert all(digest(f) == h for f, h in item['pins'].items())
        files.update(map(Path, item['pins']))
    files.update((Path(__file__), panel.OUT, HISTORY[914], Path(metrics.__file__)))
    practice = read(native.phase.TRAIN)['games']
    games = read(HISTORY[914])['games']
    learner = native.model(files)
    direction = panel.Direction(practice)
    limits = np.asarray(data['limits'])
    previous = read(native.phase.ROOT/'panel_914.json.gz')['rows']
    assert len(data['rows']) == len(previous) == 113
    checks = 0
    for row, orig in zip(data['rows'], previous, strict=True):
        meta, ids, trials = row['meta'], row['index'], row['trials']
        i, j = meta['i'], meta['j']
        g = games[i]
        p, = g['points']
        a = g['requests'][j-1]['recovery']+4
        t = g['requests'][j]['tick']
        c = next(k for k in range(a, t) if p['obs'][k][0])
        assert (g['requests'][j]['choice']['f'], p['card']['id'], orig['base']) == (
            meta['f'], meta['uid'], meta['base'])
        assert (a, c, t, p['obs'][a][1], p['obs'][a][3], p['obs'][c][3]) == (
            meta['start'], meta['credit'], meta['cue'], meta['outgoing'], meta['initial'], meta['ref'])
        obs = p['obs']
        assert [o[1] for o in obs[c:t]] == meta['packets']
        np.testing.assert_array_equal(meta['origin'], np.array(p['actions'][a:c])[:, :5])
        labels, details = panel.plans(learner, direction, limits, meta)
        assert labels.keys() == ids.keys() and set(ids.values()) == set(range(len(trials)))
        assert all(details[k] == row['details'][k] for k in ('guess', 'active', 'use'))
        for k, tape in labels.items():
            np.testing.assert_array_equal(trials[ids[k]]['tape'], tape)
        # No branch sees the next optical packet until after its current write.
        bias = .55 if details['guess'] >= 0 else -.55
        for k in range(t-c+1):
            u, *_ = prior.move(np.asarray(meta['initial']), direction.ready, limits,
                               bias, c-a, meta['packets'][:k])
            np.testing.assert_array_equal(u, labels['learned'][:c-a+k])
        np.testing.assert_array_equal(labels['learned'][:t-a], labels['merge'][:t-a])
        base = trials[ids['base']]
        assert [q['win'] for q in base['grades']] == [q[0] for q in orig['wins']]
        assert [q['hit'] for q in base['grades']] == [q[0] for q in orig['hits']]
        np.testing.assert_allclose(base['history'], [o[2] for o in obs[a:t+1]], rtol=0., atol=1.e-7)
        for rec in trials:
            checks += len(rec['grades'])
            if rec['reason']:
                assert not rec['grades']
                continue
            assert len(rec['grades']) == 3 and len(rec['history']) == t-a+1
            assert all(not g['win'] or g['hit'] for g in rec['grades'])
            np.testing.assert_allclose(rec['history'][-1], rec['q'][0], rtol=0., atol=1.e-10)
    assert checks == data['checks']


def get(row, role):
    return row['trials'][row['index'][role]]


def grade(row, role):
    trial = get(row, role)
    if trial['reason']:
        return [False]*3, False
    return [g['win'] for g in trial['grades']], trial['grades'][0]['hit']


def comparable(row):
    return min(len(v['history'])+min(len(v.get('q', [])), 46)-1 for v in row['trials'])


def motion(rows, role):
    points = []
    for row in rows:
        v = get(row, role)
        n = comparable(row)
        if n < 4:
            continue
        q = (v['history'][:-1]+v.get('q', []))[:n]
        assert len(q) == n
        points.append(dict(actions=v['tape'][:n-1], obs=[[None, None, x] for x in q]))
    return dict(n=len(points), **metrics.motion([dict(points=points)]))


def results(rows, role):
    records = [get(r, role) for r in rows]
    wins, hits = map(np.array, zip(*(grade(r, role) for r in rows)))
    ordinary, touches = map(np.array, zip(*(grade(r, 'base') for r in rows)))
    win, old = wins[:, 0], ordinary[:, 0]
    stable = wins.all(1)
    active = np.array([r['details']['active'] for r in rows], bool)
    radius = np.array([x['grades'][0]['radius'] or np.inf if x['grades'] else np.inf for x in records])
    return dict(guard=dict(Counter(x['reason'] for x in records if x['reason'])),
                touches=int(hits.sum()), added=int((hits & ~touches).sum()), lost=int((~hits & touches).sum()),
                legal=wins.sum(0).tolist(), gains=int((win & ~old).sum()), losses=int((~win & old).sum()),
                previously_untouched=int((win & ~touches).sum()), active=int((active & win).sum()),
                stable=int(stable.sum()), stable_rescues=int((stable & ~old).sum()),
                untouched_stable=int((stable & ~touches).sum()),
                inside=int((win & (radius <= .05)).sum()), inside_rescues=int((win & ~old & (radius <= .05)).sum()),
                stable_lost=int((~stable & ordinary.all(1)).sum()),
                changed=[[r['meta']['i'], r['meta']['j'], bool(win[i]), bool(stable[i])]
                         for i, r in enumerate(rows) if win[i] != old[i]], motion=motion(rows, role))


def limits(rows):
    lower = np.array(read(panel.OUT)['limits'])[1, 1:3]
    cases = []
    for r in rows:
        if not r['details']['active']:
            continue
        m = r['meta']
        role = 'plus' if m['f'][0] > 0 else 'minus'
        u, old = get(r, role), get(r, 'base')
        effect = {}
        if not u['reason']:
            a, b = [np.array(x['grades'][0]['approach']) for x in (old, u)]
            push = np.linalg.norm(b[4:7]-a[4:7])
            effect = dict(shift_mm=float(1000*push), dt_ms=float(1000*(b[0]-a[0])),
                          clearance_rad=[(x[11:13]-lower).tolist() for x in (a, b)],
                          radius=u['grades'][0]['radius'], exit=u['grades'][0]['exit'][2:5])
        cases.append(dict(i=m['i'], j=m['j'], role=role, correct=r['details']['use']['learned'],
                          earliest=prior.move(np.asarray(m['initial']), np.asarray(m['ref']),
                                              np.array(read(native.PILOT)['limits']), 0., m['credit']-m['start'],
                                              m['packets'])[3], **effect,
                          grades={name: grade(r, name) for name in r['index']}))
    return cases


def summarize(data):
    rows = data['rows']
    roles = list(rows[0]['index'])
    active = limits(rows)
    possible = [any(grade(r, k)[0][0] for k in ('minus', 'plus')) for r in rows]
    permit_old = [x or grade(r, 'base')[0][0] for r, x in zip(rows, possible)]
    return dict(checks=data['checks'], n=len(rows), active=active, correct=sum(a['correct'] for a in active),
                both_signs=sum(possible), with_original=sum(permit_old),
                direction_correct=sum(r['details']['guess']*r['meta']['f'][0] > 0 for r in rows),
                control_us=np.percentile([r['details']['us'] for r in rows], [50, 95, 100]).tolist(),
                results={k: results(rows, k) for k in roles})


def run():
    files, data = set(), read(panel.OUT)
    verify(data, files)
    report = summarize(data)
    print('Control', report['control_us'], 'active', len(report['active']), report['correct'])
    for name, rec in report['results'].items():
        print(name, *[rec[k] for k in ('touches', 'added', 'legal', 'gains', 'losses', 'previously_untouched',
                                       'stable', 'stable_rescues', 'untouched_stable', 'guard')])
    report.update(pins=pins(files))
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
