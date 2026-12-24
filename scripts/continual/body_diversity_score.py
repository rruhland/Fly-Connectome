"""CL864. Reconstruct each posterior before forecasting and verify direct play."""
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import body_diversity as job, wrist_return_score as base

ROOT, run, sim = job.ROOT, job.run, job.sim
audit, timing = base.audit, base.timing


def posterior(row, role, state, check=False):
    """Dense, all-axis solve independent of the actor rank-one update."""
    prior = job.prior(state, role)
    tape = row['prefix']['prep'] + row['trace']
    x, y = run.base.history([dict(issued=t['issued'], measured=[0, *t['encoder'], 0]) for t in tape])
    g = np.linalg.inv(prior['P'])
    b = g @ prior['mean']
    errors = []
    for i, (z, obs) in enumerate(zip(x, y, strict=True)):
        design = (np.eye(3)[:, :, None]*z[:, None, :]).reshape(3, 24)
        estimate = design @ np.linalg.solve(g, b)
        t = tape[i+1]
        if check and 'pred' in t:
            np.testing.assert_allclose(t['pred'], estimate, atol=1e-10, rtol=0)
        if role not in ('fixed', 'single'):
            g += design.T @ design
            b += design.T @ obs
        if check and t.get('readout'):
            np.testing.assert_allclose(t['readout']['weights'], np.linalg.solve(g, b).reshape(3, 8),
                                       atol=1e-10, rtol=0)
        if t.get('started') and not t.get('stopped'):
            errors.append(np.abs(estimate-obs))
    return dict(n=len(errors), first=float(np.mean(errors[:5])) if errors else None,
                all=float(np.mean(errors)) if errors else None)


def evaluate(row, case, role, engine, actuator, g):
    base.hands(row)
    for d in row['detections']:
        w = d['wrist']
        if w and job.room.missing(w['stamp'], row['seed']+1):
            assert w['ball'] is None
    last = 59 if row['level'] is None else 239
    with patch.object(sim.motor.long_offer, 'LAST', last):
        view, info = audit.prior.verify(row, *run.arguments(case, role), job.bind(engine, g, role))
    if row['level'] is None:
        return dict(seed=row['seed'], allowed=any(t['started'] for t in view['trace']),
                    wrote=any(any(t['issued']) for t in view['trace']), **info), None
    metric = audit.full.measure(view, info, g)
    short = dict(view, trace=view['trace'][:75])
    early = audit.prior.audit.panel_score.audit.base.base.evaluate(short)
    metric['movement'] = {k: early[k] for k in ('actual', 'target')}
    metric['hand'] = base.wrist(row)
    return metric, audit.hold.audit(row, actuator)


def verify(g):
    start = process_time()
    seq = iter(sim.play.read(job.path(g)))
    priors = json.loads(job.STATE.read_text())
    batch = list(job.room.jobs(g))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if run.alternate(g) else 'original'
    records = []
    with (job.room.view(g),
          patch.object(timing.face_response, 'packets', lambda r: timing.packets(r, cost)),
          run.study.control.calibrated_engine(job.SCRIPT, (d for c, d in batch for _ in job.ROLES)) as engine,
          subprocess.Popen(['node', str(audit.PLANT), mech], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case, d in batch:
            rows = {}
            for k in job.ROLES:
                row = rows[k] = next(seq)
                timing.timing(row, cost)
                record, hold = evaluate(row, case, k, engine, actuator, g)
                record['prediction'] = posterior(row, k, priors, True)
                record['same_commands'] = posterior(rows['broad'], k, priors)
                ref = rows[{'single': 'narrow'}.get(k, 'broad')]
                record['first_different'] = audit.comparison.match(row, ref)
                records.append((k, record, hold))
    assert next(seq, None) is None and actuator.returncode == 0
    return records, process_time()-start


def decide(scores, effects, motion, settle):
    def contrasts(key):
        def delta(k, ref):
            return scores[k][key]-scores[ref][key]
        return dict(online=delta('broad', 'fixed'), diversity=delta('broad', 'narrow'),
                    interaction=delta('broad', 'fixed')-delta('narrow', 'single'))
    change = {k: contrasts(k) for k in ('pair', 'triple', 'all_active', 'target_hits')}
    early = [change[k] for k in ('pair', 'triple')]
    current = motion['broad']
    def stable(k):
        m = motion[k]
        return (current['motion']['actual']['jerk_per_speed'] <= 1.1*m['motion']['actual']['jerk_per_speed']
                and current['reversals_per_s'] <= 1.1*m['reversals_per_s'])
    refs = ['fixed', 'narrow']
    def excursion(k):
        return settle['assigned'][k]['excursion']['median']
    checks = dict(gain=any(min(c.values()) > 0 for c in early),
                  protect=all(min(c['online'], c['diversity']) >= 0 for c in early),
                  trim=all(effects[k]['active']['drop_best'] > 0 for k in refs),
                  permission=not current['early'] and all(scores['broad']['misses'] <= scores[k]['misses']
                                                           for k in refs),
                  motion=all(stable(k) for k in refs),
                  settling=bool(settle['common']) and all(excursion('broad') <= excursion(k) for k in refs))
    return dict(change=change, checks=checks, advance=all(checks.values()))


def report():
    start = process_time()
    assert job.train() == json.loads(job.STATE.read_text())
    for g in job.room.ROOMS:
        for _, (r, estimate) in job.room.jobs(g):
            assert run.study.infer([r])[0]['local'] == estimate
    groups, waits, holds, cpu = base.collect(job.ROLES, verify, job.room.ROOMS)
    assert all(len(v) == 8 for v in groups.values()) and all(len(v) == 4 for v in waits.values())
    result = audit.comparison.grade(groups, waits, holds, target='broad')
    for key in ('specific', 'improved', 'tests'):
        result.pop(key)
    result.update(decide(*(result[k] for k in ('scores', 'effects', 'motion', 'settle'))))
    result['public_error'] = {
        k: {key: float(np.mean([r['same_commands'][key] for r in rows if r['same_commands']['n']]))
            for key in ('first', 'all')} for k, rows in groups.items()}
    files = [ROOT/'PROTOCOL.md', job.STATE, job.source.DONOR, job.room.CAL, job.pair.host.CAL,
             audit.PLANT, Path('scripts/continual/body_diversity.cjs'), Path('scripts/continual/wrist_return.cjs'),
             Path(__file__), *[Path(m.__file__) for m in (job, job.room, base, job.room.optics,
                             job.pair, job.source, job.pair.host, run, timing, audit, audit.comparison)],
             *[job.path(g) for g in job.room.ROOMS]]
    hashes = {str(p.resolve().relative_to(Path.cwd())): base.digest(p) for p in files}
    out = dict(result, groups=groups, holds=holds, waits=waits, hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(out, separators=(',', ':'), allow_nan=False)+'\n')
    print(result['scores'], result['checks'], result['public_error'])
    print('CPU', cpu+process_time()-start)


if __name__ == '__main__':
    report()
