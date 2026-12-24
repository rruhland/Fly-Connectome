"""CL937. Inspect where and how the ball touches in matched practice attempts."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motion_search as job
from .motion_search import engine, states, digest, worker, load

ROOT = Path('artifacts/cl937_contact_location')
RADIUS = .076


def restore(row, role, limits):
    d = row['scores'][role]
    noise = np.random.default_rng(936000+row['game']).normal(size=(6, 16, 11))
    noise[0, 0] = 0.
    y = iter(np.array(d['costs']).reshape(6, 16))
    codes, _ = job.search(np.array(row['code']), noise, role in job.ROLES[:2], lambda _: next(y))
    np.testing.assert_array_equal(codes[d['best']], d['codes'])
    rate = np.array(row['rate']) if role.startswith('pace') else np.zeros(5)
    batch = job.tapes(codes, rate, row['lead'], 60*row['f'][2], np.array(row['ref']), limits)
    assert job.prior.stamp(batch) == d['stamp']
    return batch


def inspect(out, trace):
    a, v = out['approach'], out['exit']
    hits = np.flatnonzero(a[:, 18] == 1)
    offset = trace[hits, :3]-a[hits, 4:7]
    normal = a[hits, 7:10]
    tangent = offset-normal*np.sum(offset*normal, axis=1, keepdims=True)
    radii = np.linalg.norm(tangent, axis=1)
    assert np.isfinite(radii).all()
    return [dict(i=int(i), radius=float(radius), legal=bool(out['legal'][i]),
                 approach=a[i].tolist(), exit=v[i].tolist(), before=trace[i].tolist())
            for i, radius in zip(hits, radii, strict=True)]


def grade(rows):
    def count(group):
        attempts = [r['touches'] for r in group]
        def n(fn):
            return [sum(any(fn(t) for t in a) for a in attempts),
                    sum(sum(fn(t) for t in a) for a in attempts)]
        return dict(n=len(group), hit=n(lambda t: True), inside=n(lambda t: t['radius'] <= RADIUS),
                    separated=n(lambda t: t['exit'][1] > 0),
                    forward=n(lambda t: t['exit'][1] > 0 and t['exit'][3] > 1.),
                    legal=n(lambda t: t['legal']), face_legal=n(lambda t: t['legal'] and t['radius'] <= RADIUS))
    low = count([r for r in rows if r['height'] < 1.1])
    high = count([r for r in rows if r['height'] >= 1.1])
    return dict(low=low, high=high, reach=high['n']-high['inside'][0] >= 4,
                strike=high['inside'][0]-high['face_legal'][0] >= 4)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt2160_deep_contact as view
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (job, job.pace, job.effect_practice.flight, job.prior, states,
        states.capture, engine, worker, engine.access, engine.access.stand, engine.native, advance,
        advance.a, t, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, view))
    history = load(job.ROOT/f'case-{slot}.json.gz', files)['rows']
    index = {(r['id'], r['leg']): r for r in history}
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for s, p, tick, j, request, h in states.cases(slot, files):
                uid = p['card']['id']
                if (uid, j) not in index:
                    continue
                row = index.pop((uid, j))
                assert request['tick']-tick == row['lead']
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                batch = restore(row, 'pace', hand.limits)
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']), \
                        patch.object(advance, 'LEAD', 14+row['lead']):
                    out, trace = advance.extended(a, sim, cut, False, batch)
                d = row['scores']['pace']
                np.testing.assert_array_equal(out['legal'].astype(bool), d['legal'])
                np.testing.assert_array_equal(out['approach'][:, 18] == 1, d['hit'])
                np.testing.assert_allclose(job.cost(out), d['costs'], rtol=1.e-12, atol=1.e-12)
                touches = inspect(out, trace)
                rows.append(dict(id=uid, game=row['game'], leg=j, height=row['f'][1], touches=touches))
                print(slot, row['game'], len(touches), min((t['radius'] for t in touches), default=None), flush=True)
            assert not index
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


def main():
    files = {Path(__file__)}
    data = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    rows = [r for d in data for r in d['rows']]
    assert len(rows) == len({r['id'] for r in rows}) == 19
    result = grade(rows)
    print(result)
    worker._write(ROOT/'results.json', dict(**result, cpu=sum(d['cpu'] for d in data),
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1])) if len(sys.argv) > 1 else main()
