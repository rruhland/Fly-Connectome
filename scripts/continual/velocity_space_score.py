"""CL883. Reconstruct search, selected commands, movement and outcomes."""
from pathlib import Path
from time import process_time

import numpy as np

from . import velocity_space as job, motion_quality as motion
from .racket_drive_score import audit

ROOT = job.ROOT


def verify_search(row, limits):
    rng = np.random.default_rng([883, row['id']])
    center, cov = np.zeros(10), np.eye(10)
    best, minimum, awarded = center.copy(), np.inf, None
    seen = set()
    tape = np.array(row['u'][0])
    for batch in row['rounds']:
        assert len(seen) < 2
        z = job.sample(rng, center, cov, best)
        np.testing.assert_array_equal(z, batch['z'])
        a, loss = map(np.asarray, (batch['awards'], batch['scores']))
        u = job.generate(row['ref'], tape, 60*row['key'][2], z, limits)
        assert np.all(np.abs(u) <= .8) and np.all(u[:, :4] == tape[:4])
        stable = a.all(1)
        seen.update(u[i].tobytes() for i in np.flatnonzero(stable))
        dist = np.mean(np.abs(u-tape), axis=(1,2))
        np.testing.assert_array_equal(loss[stable], -2.+dist[stable])
        partial = a[:, 0] & ~stable
        np.testing.assert_array_equal(loss[partial], -1.+dist[partial]/2.)
        assert np.all(loss[~a[:, 0]] >= 0)
        i = int(np.argmin(loss))
        if loss[i] < minimum:
            best, minimum, awarded = z[i].copy(), loss[i], a[i]
        center, cov = job.update(z, loss, cov)
    assert len(seen) >= 2 or len(row['rounds']) == 6
    np.testing.assert_array_equal(best, row['best'])
    np.testing.assert_array_equal(awarded, row['awards'][1])
    selected = job.generate(row['ref'], tape, 60*row['key'][2], np.stack((np.zeros(10), best)), limits)
    np.testing.assert_array_equal(selected, row['u'])


def movement(rows, i):
    assert min(r['steps'][i] for r in rows) >= 31
    m = [motion.score(np.arange(31)/60, np.degrees(r['q'][i][:31]), motion.AXES)['arm'] for r in rows]
    return dict(turns=sum(q['reversals'] for q in m),
                **{k:float(np.median([q[k] for q in m])) for k in ('speed','jerk_per_speed')})


def score(rows):
    awards = np.array([r['awards'] for r in rows])
    y = awards[:, :, 0]
    stable = awards.all(2)
    pairs = np.array([np.subtract(r['exits'][1], r['exits'][0]) for r in rows if None not in r['exits']])
    halves = stable[:, 1].reshape(2, 12).sum(1).tolist()
    return dict(legal=y.sum(0).tolist(), stable=stable.sum(0).tolist(), halves=halves,
                passed=sum(halves) >= 8 and min(halves) >= 3,
                movement=[movement(rows, i) for i in range(2)],
                pairs=len(pairs), velocity_delta=np.median(pairs, axis=0).tolist() if len(pairs) else None,
                proposals=sum(len(r['rounds'])*job.BATCH for r in rows))


def report():
    start = process_time()
    files = {Path(__file__), Path(audit.__file__), Path(motion.__file__), Path(job.__file__)}
    limits = job.engine.motor.Motor(False).limits[:, :5]
    rows, cpu = [], 0.
    for i in range(4):
        d = audit.load(ROOT/f'case-{i}.json.gz', files)
        source = audit.load(job.source.ROOT/f'case-{i}.json.gz', files)
        cpu += d['cpu']
        for r, s in zip(d['rows'], (x for x in source['rows'] if x['leg']==0), strict=True):
            assert (r['id'], r['key'], r['u'][0]) == (s['id'], s['key'], s['commands'][0])
            assert r['awards'][0] == s['medium']['awards'][0]
            np.testing.assert_array_equal(r['q'][0], s['medium']['q'][0])
            verify_search(r, limits)
            rows.append(r)
    rows.sort(key=lambda r: r['game'])
    assert [r['game'] for r in rows] == list(range(24)) and len({r['id'] for r in rows}) == 24
    result = score(rows)
    print(result)
    result.update(rows=[{k: v for k, v in r.items() if k not in ('rounds', 'q', 'u')} for r in rows],
                  pins={str(f.resolve().relative_to(Path.cwd())): audit.digest(f) for f in files},
                  cpu=cpu+process_time()-start)
    job.job.worker._write(ROOT/'results.json', result)


if __name__ == '__main__':
    report()
