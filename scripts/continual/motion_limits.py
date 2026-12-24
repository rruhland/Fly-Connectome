"""CL940. Match nominal replays and isolate tracking from guard terminations."""
from collections import Counter
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import track_teacher as teacher
from .track_teacher import job, states, engine, worker, digest, load

ROOT = Path('artifacts/cl940_motion_limits')
STOPS = ('horizon', 'speed', 'clearance', 'after_landing', 'obstacle', 'illegal_touch',
         'bad_bounce', 'repeat', 'wrong_side', 'expired', 'past_target', 'out')


def instrument(src):
    # Use the unused first ball record for terminal metadata. Joint traces
    # and the entire scoring path, including every break, stay in place.
    pieces = src.split('fault = true;')
    assert len(pieces) == len(STOPS)
    s = pieces[0]
    for i, part in enumerate(pieces[1:], 1):
        extra = ('stop[2] = j; stop[3] = d->qvel[active_dofs[j]]; stop[4] = speed_limit;' if i == 1
                 else 'stop[2] = first_geom; stop[3] = second_geom;' if i == 2 else '')
        s += f'''fault = true;
                    if (traces) {{
                        double* stop = traces + static_cast<size_t>(i) * frames * 17;
                        stop[0] = {i}; stop[1] = d->time - start; {extra}
                    }}''' + part
    marker = 'std::copy(d->qvel + vel, d->qvel + vel + 3, record + 3);'
    assert s.count(marker) == 1
    return s.replace(marker, marker+' if (t == 0) std::fill_n(record, 6, 0.);')


def collect(a, sim, cut, long, fn, batch):
    length = engine.native.advance.a.LENGTH
    u = np.pad(batch, ((0, 0), (0, length-batch.shape[1]), (0, 0)))
    trace = np.full((len(u), 120, 17), np.nan)
    native = sim.trajectories

    def record(*args, **kwargs):
        return native(*args, traces=trace, **kwargs)

    cut.restore(a)
    with patch.object(sim, 'trajectories', record), patch.multiple(long.C, N=length, compiled=lambda: fn):
        out = long.P.E.measure(sim, cut.args, u)
    return out, trace


def summarize(trace, target, name, best, hit):
    n = int(np.isfinite(trace[:, 6]).sum())
    reason, seconds, index, value, limit = trace[0, :5]
    stop = STOPS[int(reason)]
    stop_tick = float(60*seconds) if reason else float(n)
    t = int(np.floor(target+1.e-8))
    valid = t < n and stop_tick >= target-1.e-8
    diff = trace[t-1, 11:16]-trace[t, 6:11] if valid else None
    return dict(role=name, target=float(target), stop=stop, stop_tick=stop_tick, valid=bool(valid),
                detail=[int(index), float(value), float(limit)], error=diff.tolist() if valid else None,
                best=bool(best), hit=bool(hit), n=n)


def grade(rows):
    def group(rs):
        valid = [x for x in rs if x['valid']]
        early = [x for x in rs if not x['valid']]
        stops = dict(Counter(r['stop'] for r in early))
        speed = dict(Counter(str(r['detail'][0]) for r in early if r['stop'] == 'speed'))
        d = dict(n=len(rs), reached=len(valid), stops=stops, speed=speed,
                 contacts=sum(r['hit'] for r in rs))
        if valid:
            e = np.array([x['error'] for x in valid])
            d.update(median=np.median(e, axis=0).tolist(), absolute=np.median(abs(e), axis=0).tolist(),
                     norm=float(np.median(np.linalg.norm(e, axis=1))))
        return d
    result = {}
    for role in ('early', 'usual', 'won'):
        subset = [r for r in rows if r['role'] == role]
        result[role] = group(subset)
        if role != 'won':
            result[role+'_best'] = group([r for r in subset if r['best']])
    return result


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (states, states.capture, teacher, job, job.base,
        job.base.original, job.memory, job.prior, job.pace, job.effect_practice.flight,
        engine, engine.native, engine.native.advance, engine.native.advance.a, worker, engine.access,
        engine.access.stand, t, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    cases = load(teacher.ROOT/'results.json', files)['rows']
    index = {(x['id'], x['leg']): x for x in cases}
    bank, excluded, _ = job.prior.training(files)
    a, hand, sim, stock, guard = engine.access.setup(t, min(os.sched_getaffinity(0)), np.zeros(3))
    rows, logs = [], []
    try:
        inject = long.C.B.inject
        with patch.object(long.C.B, 'inject', lambda src: inject(instrument(src))), \
                patch.object(long, 'LENGTH', engine.native.advance.a.LENGTH):
            fn = long.compiled.__wrapped__(False)
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for slot in range(4):
                for s, p, tick, j, r, h in states.cases(slot, files):
                    uid = p['card']['id']
                    f = np.array(r['choice']['f'])
                    lead = r['tick']-tick
                    ref = np.array(h['ref'][:5])
                    x = index.pop((uid, j), None)
                    if x is None:
                        if f[1] < 1.1 or j >= p['offers']-1:
                            continue
                        assert uid not in excluded
                        tape = job.base.replay(bank, f, ref, hand.limits, r['revision'])
                        batch = np.vstack((np.zeros((lead, 5)), tape))[None]
                    else:
                        batch = teacher.tapes(np.array(x['code']), lead, ref, hand.limits)
                        assert job.prior.stamp(batch) == x['stamp']
                    engine.access.relocate(a, s, hand, long, np.zeros(3))
                    assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                    cut = long.P.cache._Cut(s['state'], False, args)
                    with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                        out, trace = collect(a, sim, cut, long, fn, batch)
                    hit = out['approach'][:, 18] == 1
                    if x is None:
                        assert hit[0] and out['legal'][0]
                        targets, names, best = [60*out['approach'][0, 0]], ['won'], []
                    else:
                        np.testing.assert_array_equal(np.isfinite(np.array(x['y'][0], float)), hit)
                        np.testing.assert_array_equal(out['legal'].astype(bool), x['legal'][0])
                        targets = np.array(x['code'])[:, -1]
                        names = np.repeat(teacher.WINDOWS, 2*teacher.N).tolist()
                        best = np.argmin(np.array(x['cost']).reshape(2, -1), axis=1)+np.arange(2)*2*teacher.N
                    for k, (target, role) in enumerate(zip(targets, names, strict=True)):
                        row = summarize(trace[k], target, role, k in best, hit[k])
                        rows.append(dict(id=uid, leg=j, trial=k, **row))
                        logs.append(trace[k, :, 6:16].copy())
    finally:
        a.close()
        stock.close()
    assert not index
    path = ROOT/'movement.npz'
    np.savez_compressed(path, joint_and_command=logs)
    files.add(path)
    result = grade(rows)
    print(result)
    worker._write(ROOT/'results.json', dict(**result, rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
