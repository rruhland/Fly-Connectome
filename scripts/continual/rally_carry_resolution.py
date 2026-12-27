"""CL1852. What survives a one-count change of resolution on the same incoming ball?"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import rally_carry_witness as witness, after_bounce_native as trial
from . import pulse_feedback as encoder, intercept_memory as motor
from .rally_carry_score import ROOT, ROLES, OUT, digest, read, pins, cpu, policy, run

RESULT = ROOT/'resolution.json'
TRIALS = ROOT/'resolution.json.gz'
ALL = (*ROLES, 'unit', 'none')


def targets(ref, tape, limits):
    step, lo, hi = limits[:, :5]
    x = [ref]
    for v in tape:
        x.append(np.clip(x[-1]+v*step, lo, hi))
    return np.stack(x)


def correct(bank, f, origin, limits, base, evidence, gain):
    change = gain*evidence
    if not change.any() or f[2]+change[2] <= 0.:
        return base.copy()
    u = motor.read(bank, f+change, origin, limits)
    u[4:8] += (u[:4]-base[:4]).mean(0)
    u[:4] = base[:4]
    return np.clip(u, -.8, .8)


def proposal(bank, limits, origin, req, estimates):
    z = req['revision']
    f = np.array(req['choice']['f'])
    evidence = z['weight']*np.array(z['delta'])
    base = motor.read(bank, f, origin, limits)
    active = 'carry' if z['length'] <= 4 else 'none'
    tapes = [correct(bank, f, origin, limits, base, evidence, estimates[active])]
    current = targets(origin, base[:4], limits)[-1]
    index = {}
    for k in ALL:
        u = correct(bank, f, origin, limits, base, evidence, estimates[k])
        rounded = np.vstack((u[:4], encoder.quantize(current, limits, u[4:])))
        for name, v in ((k, u), ('grid_'+k, rounded)):
            j = next((i for i, old in enumerate(tapes) if np.array_equal(old, v)), None)
            if j is None:
                j = len(tapes)
                tapes.append(v)
            index[name] = j
    assert index[active] == 0 and all(np.array_equal(t[:4], base[:4]) for t in tapes)
    assert np.max(abs(np.array(tapes))) <= .8
    return index, np.stack(tapes)


def inputs(files):
    proof = json.loads(witness.REPORT.read_bytes())
    assert all(digest(k) == v for k, v in proof['pins'].items())
    files.update((witness.REPORT, *map(Path, proof['pins'])))
    with np.load(witness.CUTS) as z:
        states = [dict(zip(z.files, row, strict=True)) for row in zip(*map(z.get, z.files), strict=True)]
    groups = {}
    for meta, cut in zip(proof['metadata'], states, strict=True):
        groups.setdefault(meta['key'], {})[meta['j']] = (meta, cut)
    prior = policy.donors()
    active, extra, history = [], [], {}
    for row in read(OUT)['rows']:
        if row['role'] != 'carry':
            continue
        key, panel = row['key'], row['panel']
        if key not in proof['eligible']:
            continue
        g = read(ROOT/f'{key}.json.gz')
        estimates = {k: policy.start(prior, history.get((panel, k)), k) for k in ROLES}
        for j, req in enumerate(row['requests']):
            z = req['revision']
            assert estimates['carry'].read() == z['gain']
            if j in groups.get(key, {}):
                meta, cut = groups[key][j]
                point = g['points'][meta['index']]
                vals = {k: v.read() for k, v in estimates.items()}
                vals.update(unit=1., none=0.)
                dest = active if z['length'] <= 4 else extra
                dest.append((meta, cut, point, req, vals))
            for k, m in estimates.items():
                if k != 'fixed':
                    policy.update(m, req, check=False)
        history.update({(panel, k): m for k, m in estimates.items()})
    return active, extra


def compare(rows, name, other):
    sizes, changes, starts = [], [], Counter()
    n, moved = 0, 0
    for r in rows:
        a, b = [r['index'][k] for k in (name, other)]
        wins = np.array(r['wins'], dtype=int)
        delta = int(wins[0, a]-wins[0, b])
        starts[r['key']] += delta
        n += int(a != b)
        span = min(25, r['measured'], r['steps'][a], r['steps'][b])
        q = np.asarray(r['q'][a][:span])-r['q'][b][:span]
        refs = np.asarray(r['references'][a][:span])-r['references'][b][:span]
        moved += int(np.any(refs))
        sizes.append([np.max(abs(v))/encoder.PERIOD for v in (refs, q)])
        if delta:
            changes.append(dict(key=r['key'], leg=r['leg'], delta=delta, wins=wins[:, [b, a]].sum(0).tolist()))
    net = sum(starts.values())
    return dict(changes=changes, net=net, losses=sum(c['delta'] < 0 for c in changes),
                omit=net-max(0, *starts.values()), different=n, moved=moved,
                median_count=np.median(sizes, axis=0).tolist(), max_count=np.max(sizes, axis=0).tolist(),
                below_count=(np.asarray(sizes) < 1.).sum(0).tolist())


def summary(rows):
    if not rows:
        return None
    report = {}
    for name in rows[0]['index']:
        win = np.array([np.asarray(r['wins'])[:3, r['index'][name]] for r in rows])
        touched = sum(int(r['hits'][0][r['index'][name]]) for r in rows)
        report[name] = dict(legal=int(win[:, 0].sum()), heights=win.sum(0).tolist(),
                            stable=int(win.all(1).sum()), contacts=touched)
    vs = {k: compare(rows, 'carry', k) for k in ALL[1:]}
    grid = {k: compare(rows, 'grid_carry', 'grid_'+k) for k in ALL[1:]}
    return dict(n=len(rows), scores=report, vs=vs, grid=grid)


def main():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from . import braking_credit as job, late_meeting_drive as replay, intercept_memory_trials as train
    assert not TRIALS.exists() and not RESULT.exists()
    modules = (job, job.fork, job.engine, job.engine.native, job.engine.native.advance,
               job.engine.access, replay, replay.model, long, long.P.cache, long.C, long.C.B,
               long.C.L.F, long.P.E, t, t.A, train, motor, trial, encoder, encoder.sensor)
    files = {Path(__file__), long.C.L.F.CPP, *[Path(m.__file__) for m in modules]}
    active, extra = inputs(files)
    bank = train.training(files)[0]
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for meta, s, p, req, vals in active+extra:
                if cpu() >= 105:
                    break
                tick = meta['at']
                origin = np.asarray(p['obs'][tick][3])
                index, tapes = proposal(bank, limits, origin, req, vals)
                outcome = p['placements']['delivered'][meta['leg']]
                count = min(46, len(p['obs'])-tick, req.get('recovery', req['tick']+46)-req['tick'])
                np.testing.assert_array_equal(tapes[0, :count], np.asarray(p['actions'][tick:tick+count])[:, :5])
                row = dict(meta, point=meta['index'], k=4, verified=count, estimates=vals, length=req['revision']['length'],
                           references=[targets(origin, u, limits).tolist() for u in tapes], index=index)
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                trial.evaluate(t, job, replay, (long, sim, arena), cut, tapes, row, (s, p, tick, req, outcome))
                rows.append(row)
                if len(rows) in (1, len(active)) or len(rows) % 10 == 0:
                    print(len(rows), len(active), len(extra), cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    run.save(TRIALS, dict(rows=rows, pins=pins(files), heights=trial.HEIGHTS,
                         limits=limits.tolist(), n=[len(active), len(extra)], cpu=cpu()))
    files.add(TRIALS)
    report = {}
    for key, subset in (('short', rows[:len(active)]), ('long', rows[len(active):])):
        report[key] = dict(all=summary(subset))
        for panel in policy.DECK:
            report[key][panel] = summary([r for r in subset if r['key'].startswith(str(panel)+'-')])
    result = dict(panels=report, n=len(rows), expected=len(active)+len(extra), cpu=cpu(), pins=pins(files))
    with RESULT.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
