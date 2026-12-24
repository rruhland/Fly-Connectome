"""CL916. Score actual joint motion, including the stroke to recovery transition."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import smooth_recovery as study, intercept_games_score as report, intercept_reset_score as reset
from .smooth_recovery import ROOT, train, source, digest, _write
from .intercept_games_score import review


def measure(g):
    rows = []
    for q, lo, hi, cue, initial in study.intervals(g):
        if hi <= lo:
            continue
        assert lo >= 3
        v = np.diff(q[lo-3:hi+1], axis=0)
        jerk = np.linalg.norm(np.diff(v, n=2, axis=0), axis=1)*60**3
        turns = (v[2:]*v[1:-1] < 0) & (np.minimum(abs(v[2:]), abs(v[1:-1])) > .001)
        rows.append(dict(start=lo, duration=hi-lo, peak=float(jerk.max()),
                         speed=float(abs(v[2:]).max()*60.), turns=int(turns.sum()),
                         error=float(abs(q[hi]-initial).max()) if cue else None))
    return rows


def summarize(rows):
    result = dict(n=len(rows), cues=sum(r['error'] is not None for r in rows))
    for key in ('peak', 'speed', 'error', 'duration', 'turns'):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = np.percentile(values, [50, 95, 100]).tolist() if values else []
    return result


def paired(a, b):
    first = review.checks.earlier.first(a, b)
    t = a['requests'][0].get('recovery')
    assert t == b['requests'][0].get('recovery')
    if first is not None:
        assert t is not None and first >= [0, t]
    x, y = measure(a), measure(b)
    if t is not None:
        assert x[0]['start'] == y[0]['start'] == t
    return dict(first=first, onset=t, base=x, smooth=y)


def passed(a, b, shared):
    s, t = a['motion'], b['motion']
    return (shared['smooth']['peak'][0] <= .8*shared['base']['peak'][0]
            and t['speed_jerk_ratio'][1] < s['speed_jerk_ratio'][1]
            and t['motion_per_sec'][2] < s['motion_per_sec'][2]
            and b['median'] >= a['median'] and b['zeros'] <= a['zeros']
            and b['total'] >= .9*a['total'])


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w
    start = process_time()
    files = {Path(__file__)}
    files.update(Path(m.__file__) for m in (study, report, review, reset, review.checks,
        review.checks.earlier, review.checks.audit, report.wrist, report.wrist.old, w))
    base = train.load(source.ROOT/'results.json', files)['stats']['carry']
    original = train.load(source.ROOT/'carry/live-0.json.gz', files)['games']
    cap = study.speeds(train.load(source.PRACTICE, files)['games'])
    cpu = 0.
    fresh = {}
    for slot in range(4):
        data = train.load(ROOT/f'new-{slot}.json.gz', files)
        cpu += data['cpu']
        assert [r['i'] for r in data['rows']] == list(range(slot, 24, 4))
        for row in data['rows']:
            g = fresh[row['i']] = row['game']
            assert g['complete'] and g['returns'] == len(g['requests'])-1
            assert g['points'][-1]['reason'] == 'arm_fault'
            for p, record in zip(g['points'], row['proof'], strict=True):
                assert record['events'] == w.digest_json(p['events'])
                assert record['placements'] == w.digest_json(p['placements'])
                assert record['count']['closing'] == p['closing_count']
    games = [fresh[i] for i in range(24)]
    rows = [paired(a, b) for a, b in zip(original, games, strict=True)]
    for a, b in zip(original, games, strict=True):
        assert a['requests'][0] == b['requests'][0]
    stats = review.summary(games)
    stats['motion'] = report.motion(games)
    comparison = reset.compare(stats, base)
    del comparison['passed']
    shared, full = {}, {}
    for k in ('base', 'smooth'):
        shared[k] = summarize([r[k][0] for r in rows if r['onset'] is not None])
        full[k] = summarize([v for r in rows for v in r[k]])
    comparison['passed'] = passed(base, stats, shared)
    print(stats['scores'], stats['total'], stats['median'], stats['zeros'], comparison)
    print(shared, full)
    _write(ROOT/'results.json', dict(stats=stats, cap=cap.tolist(), comparison=comparison, rows=rows,
        shared=shared, full=full, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
