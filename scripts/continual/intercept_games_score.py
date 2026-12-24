"""CL909. Check native play, pairing, movement and optical memory."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import live_revision_score as review, visual_prediction_score as wrist
from . import intercept_games as job
from .intercept_games import DECK, ROOT, ROLES, digest, train
from .fresh_revision import _read, _write


def motion(games):
    info = wrist.describe(games)
    fault_contacts = [g['points'][-1]['placements']['delivered'][-1]['near_contact'] is not None
                      for g in games]
    info['fault_contacts'] = sum(fault_contacts)
    # Sum joint velocity changes and jerk at the same sample rate. Each
    # game gets the same weight. Exclude steps crossing a serve restart.
    totals = []
    for g in games:
        seconds, speed2, jerk2 = 0., 0., 0.
        for p in g['points']:
            q = np.array([o[2][:5] for o in p['obs']])
            v = 60.*np.diff(q, axis=0)
            seconds += len(v)/60.
            speed2 += (v*v).sum()
            jerk2 += ((np.diff(v, n=2, axis=0)*3600.)**2).sum()
        totals.append([np.sqrt(speed2/(seconds*60.)), np.sqrt(jerk2/speed2)])
    info['speed_jerk_ratio'] = np.mean(totals, axis=0).tolist()
    # Additional diagnostic. Split motion at the controller's recorded
    # recovery boundary. Keep jerk peaks separate from mean movement.
    phases = {'stroke': [], 'recovery': []}
    for g in games:
        obs = [o for p in g['points'] for o in p['obs']]
        q = np.array([o[2][:5] for o in obs])
        boundaries = np.cumsum([len(p['obs']) for p in g['points']])
        for i, r in enumerate(g['requests']):
            start = r['tick']
            end = r.get('recovery', min(start+46, len(q)-1))
            stop = g['requests'][i+1]['tick'] if i+1 < len(g['requests']) else len(q)-1
            for phase, lo, hi in [('stroke', start, end), ('recovery', end, min(end+24, stop))]:
                hi = min(hi, int(boundaries[boundaries > start][0])-1)
                if hi-lo < 4 or (phase == 'recovery' and 'recovery' not in r):
                    continue
                v = np.diff(q[lo:hi+1], axis=0)
                turns = (v[1:]*v[:-1] < 0) & (np.minimum(abs(v[1:]), abs(v[:-1])) > .001)
                peak = float(np.linalg.norm(np.diff(v, n=2, axis=0), axis=1).max()*60**3)
                phases[phase].append([peak, int(turns.sum())])
    info['phases'] = {k: dict(n=len(v), peak_jerk=np.percentile(np.array(v)[:, 0], [50, 95, 100]).tolist(),
                              turns=float(np.mean(np.array(v)[:, 1]))) for k, v in phases.items()}
    return info


def compare(stats):
    def paired(a, b):
        d = np.subtract(stats[a]['scores'], stats[b]['scores'])
        return dict(net=int(d.sum()), without_best=int(d.sum()-d.max(initial=0)),
                    longer=int(sum(d>0)), shorter=int(sum(d<0)),
                    saved=[i for i, (x, y) in enumerate(zip(stats[a]['scores'], stats[b]['scores'], strict=True))
                           if x and not y],
                    lost=[i for i, (x, y) in enumerate(zip(stats[a]['scores'], stats[b]['scores'], strict=True))
                          if not x and y])
    initial = paired('initial', 'rolling')
    carried = {k: paired('carry', k) for k in ROLES[:-1]}
    a, b, c = (stats[k] for k in ('initial', 'rolling', 'carry'))
    acquired = (initial['net'] > 0 and initial['without_best'] > 0
                and a['median'] > b['median'] and a['zeros'] <= b['zeros']+1)
    credit = all(carried[k]['without_best'] > 0 and c['median'] >= stats[k]['median']
                 and c['zeros'] <= stats[k]['zeros'] for k in ('initial', 'unit'))
    return dict(initial=initial, carry=carried, acquired=acquired, credit=credit)


def run():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__), ROOT/'sources.json.gz'}
    files.update(Path(m.__file__) for m in (review, review.checks, review.checks.audit,
        review.checks.audit.audit, review.checks.audit.timing, wrist, wrist.old, job, job.replay))
    deck = train.load(DECK, files)['deck']
    assert all(digest(k) == v for k, v in _read(ROOT/'sources.json.gz').items())
    cpu = 0.
    stats, offers = {}, {}
    for i, role in enumerate(ROLES):
        games, cost = review.verify(ROOT, role, i, files)
        cpu += cost
        assert [g['points'][0]['card'] for g in games] == deck['assessment']
        if role == 'initial':
            assert not any(g['history'] for g in games)
        else:
            offers[role] = review.feedback(games, role)
        s = review.summary(games)
        s['motion'] = motion(games)
        stats[role] = s
        assert s['later'][0] == s['motion']['replies'] == s['total']-s['opponent_misses']
        print(role, s['total'], s['median'], s['zeros'], s['max'], s['halves'], s['scores'])
    comparison = compare(stats)
    print(comparison)
    _write(ROOT/'results.json', dict(stats=stats, offers=offers, comparison=comparison,
        cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run()
