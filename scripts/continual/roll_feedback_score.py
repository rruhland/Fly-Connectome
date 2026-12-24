"""Replay CL867 and contrast angle alignment on common contact ordinals."""
import json
from math import degrees
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import roll_feedback as job, flight_error_score as previous

ROOT, run, sim, donor = job.ROOT, job.run, job.sim, job.donor
base, audit, timing = previous.base, previous.audit, previous.timing


def check_weights(row):
    tape = row['trace']
    u = np.array([t['issued'][4] for t in tape])
    q = np.rint(np.array([t['measured'][4] for t in tape])/donor.STEP)*donor.STEP
    prior = np.array([0,.25,.5,.25,0,0,0,0])
    if row['role'] == 'shift':
        y = np.diff(np.r_[0,q[:-1]])
    else:
        y = np.diff(q)
    x = np.lib.stride_tricks.sliding_window_view(np.pad(np.diff(u,prepend=0.), (7,0)),8)[:,::-1]
    for i,t in enumerate(tape):
        note = t['roll']
        assert bool(note) == (t['started'] and not t['stopped'])
        if note is None:
            continue
        assert note['angle'] == q[i]
        w = prior
        if row['role'] in ('online','shift'):
            a = x[:i]
            w = np.linalg.solve(a.T@a+.25*np.eye(8), a.T@y[:i]+.25*prior)
        np.testing.assert_allclose(note['w'], w, atol=1e-11, rtol=0)
        if note['pred']:
            h = note['h']
            goal = degrees(t['across']['ask'])
            assert abs(goal-note['goal']) < 1e-12
            # Independently integrate the full lag matrix for all earlier changes.
            def gain(ages):
                return np.clip(ages[:,None]-np.arange(8), 0,1)@w
            past = i-np.arange(i)
            pending = q[i]+np.diff(u[:i],prepend=0.)@(gain(h+past)-gain(past))
            future = gain(h-np.arange(int(np.ceil(h))))
            delta = (goal-pending)*future[0]/(.35**2+future@future)
            np.testing.assert_allclose([note['pred']['pending'],note['pred']['change']],
                                       [pending,delta],atol=1e-10,rtol=0)


def alignment(row):
    trace = row['trace']
    times = [t['i']/30 for t in trace]
    angles = [t['measured'][4] for t in trace]
    out = []
    for n,c in enumerate(row['contacts'][1:],2):
        time = c['time']
        requests = [t for t in trace if t['across']['ask'] is not None and
                    2/30-1e-9 <= time-t['i']/30 <= .200000001]
        if requests and time <= times[-1]:
            last = requests[-1]
            actual = float(np.interp(time,times,angles))
            goal = degrees(last['across']['ask'])
            out.append(dict(n=n,tick=last['i'],actual=actual,goal=goal,error=abs(actual-goal)))
    return out


def verify(g):
    start = process_time()
    seq = iter(sim.play.read(job.path(g)))
    batch = list(donor.room.jobs(g))
    cost = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if run.alternate(g) else 'original'
    records = []
    old = iter(r for r in sim.play.read(job.prev.path(g)) if r['role'] == 'center')
    with (donor.room.view(g),
          patch.object(timing.face_response,'packets',lambda r: timing.packets(r, cost)),
          run.study.control.calibrated_engine(job.SCRIPT,(d for c,d in batch for _ in job.ROLES)) as engine,
          subprocess.Popen(['node', str(audit.PLANT), mech], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (case,_),ref in zip(batch,old,strict=True):
            rows = {}
            for k in job.ROLES:
                r = rows[k] = next(seq)
                timing.timing(r, cost)
                base.hands(r)
                previous.validate(dict(r,role='center'))
                check_weights(r)
                if k == 'table':
                    for t,u in zip(r['trace'],ref['trace'],strict=True):
                        assert all(t[x] == v for x,v in u.items())
                change = audit.comparison.match(r,rows['table'])
                act = job.prev.wrap(job.begin(engine,g,k), 'center')
                with patch.object(sim.motor.long_offer,'LAST',job.prev.last(case)):
                    view, info = audit.prior.verify(r,*run.arguments(case,k),act)
                if case[1] is None:
                    m = dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']),**info)
                    hold = None
                else:
                    m = audit.full.measure(view,info,g)
                    short = dict(view,trace=view['trace'][:75])
                    early = audit.prior.audit.panel_score.audit.base.base.evaluate(short)
                    m['movement'] = {key:early[key] for key in ('actual','target')}
                    m.update(hand=base.wrist(r),change=change,angle_errors=alignment(r))
                    hold = audit.hold.audit(r,actuator)
                records.append((k,m,hold))
    assert next(seq,None) is None and actuator.returncode == 0
    return records, process_time()-start


def grade(groups,waits,holds):
    d = audit.comparison.grade(groups,waits,holds,target='online')
    tests = d.pop('tests')
    d.pop('improved')
    d.pop('specific')
    x = {k:{(r['seed'],a['n']):a for r in rows for a in r['angle_errors']} for k,rows in groups.items()}
    common = sorted(set.intersection(*(set(v) for v in x.values())))
    mae = {k:mean(v[j]['error'] for j in common) for k,v in x.items()}
    checks = {}
    for k,e in d['effects'].items():
        checks[k] = dict(early=min(e['pair']['net'],e['triple']['net']) >= 0,
                         active=e['active']['drop_best'] > 0,band=e['band']['net']>=0,
                         permission=tests[k]['permission'] and d['scores']['online']['misses']<=d['scores'][k]['misses'],
                         angle=mae['online'] < mae[k])
    checks['motion'] = {k:tests['table'][k] for k in ('moving','settling')}
    return dict(d,mae=mae,matched=len(common),checks=checks,passed=all(all(v.values()) for v in checks.values()))


def main():
    start = process_time()
    groups, waits, holds, cpu = base.collect(job.ROLES, verify, donor.room.ROOMS)
    d = grade(groups, waits, holds)
    files = [ROOT/'PROTOCOL.md',Path(job.__file__),Path(__file__),Path(job.prev.__file__),Path(previous.__file__),
             donor.STATE,donor.room.CAL,job.prev.ROOT/'results.json',Path('scripts/continual/roll_feedback.cjs'),
             Path('scripts/continual/body_diversity.cjs'),Path('scripts/continual/motion_credit.cjs'),
             *[job.path(i) for i in donor.room.ROOMS]]
    hashes = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
    result = dict(d,groups=groups,waits=waits,holds=holds,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(d['scores'],d['mae'],d['checks'])
    print('CPU',cpu+process_time()-start)


if __name__ == '__main__':
    main()
