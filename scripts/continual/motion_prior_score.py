"""CL886. Independent conditioning, encoder learning and paired closed-loop replay."""
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motion_prior as job, rebound_power_score as source
from .motion_prior import ROOT, room, sim, run, donor
from .rebound_power_score import base, audit, timing, TAPS, LEVER

ROLES = ('plain', *job.ROLES)


def covariance(lags, n):
    return np.block([[lags[i-j] if i>=j else lags[j-i].T
                      for j in range(n+1)] for i in range(n+1)])


def solve(note, lags):
    h = note['h']
    lag = h-np.arange(int(np.ceil(h)))
    columns = []
    for gain, w in zip(LEVER, note['weights'], strict=True):
        p = np.clip(lag[:, None]-np.arange(len(w)), 0., 1.)@w
        rates = []
        for tap in TAPS:
            response = np.convolve(w, tap)
            rate = np.interp(lag-.5, np.arange(-1, len(response)+1), np.r_[0, response, 0])
            rates.append(rate*gain*.030)
        columns.append(np.column_stack([p, *rates]))
    # First condition analytically on the observed previous applied command,
    # then apply the outcome measurement using its own independent solve.
    design = np.stack(columns, axis=1).reshape(-1, 1+len(TAPS))
    k = covariance(lags, len(lag))
    gain = k[3:, :3] @ np.linalg.inv(k[:3, :3])
    mean = gain @ note['prev']
    cross = (k[3:, 3:]-gain @ k[:3, 3:]) @ design
    residual = np.r_[note['aim'], np.repeat(note['demand'], len(TAPS))]-note['pending']
    ridge = np.r_[.35**2, np.repeat(.016**2*len(TAPS), len(TAPS))]
    return mean[:3]+cross[:3] @ np.linalg.solve(design.T @ cross+np.diag(ridge), residual-design.T @ mean)


def validate(r, lags):
    tape = r['prefix']['prep']+r['trace']
    count = 0
    for i, t in enumerate(tape):
        note = t.get('readout')
        if not note:
            continue
        prev = np.subtract(tape[i-1]['issued'][1:4], tape[i-2]['issued'][1:4])
        np.testing.assert_allclose(note['prev'], prev, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(note['change'], solve(note, lags), atol=1e-9, rtol=0.)
        count += 1
    return count


def verify(g):
    start = process_time()
    batch = job.batch(g)
    seq = iter(sim.play.read(job.path(g)))
    old = {r['seed']:r for r in sim.play.read(job.job.path(g)) if r['role']=='plain'}
    lags = np.array(json.loads(job.PRIOR.read_text())['lags'])
    state = json.loads(donor.STATE.read_text())
    mech = 'alternate' if run.alternate(g) else 'original'
    cost = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    records = []
    with (room.view(g), patch.object(sim.motor.long_offer, 'LAST', 59),
          patch.object(timing.face_response, 'packets', lambda r: timing.packets(r,cost)),
          run.study.control.calibrated_engine(job.SCRIPT, (d for c,d in batch for _ in job.ROLES)) as engine,
          subprocess.Popen(['node',str(audit.PLANT),mech], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case, _ in batch:
            seed = case[0]['seed']
            for k in job.ROLES:
                r = next(seq)
                assert r['role']==k and r['seed']==seed
                timing.timing(r,cost)
                base.hands(r)
                source.ref.validate(dict(r,role='center'))
                first = audit.comparison.match(r, old[seed])
                prediction = source.ref.source.posterior(r, 'fixed' if k=='frozen' else 'broad', state, True)
                count = validate(r, job.prior(lags,k))
                play = job.job.prev.wrap(job.begin(engine,g,k),'center')
                view, info = audit.prior.verify(r,*run.arguments(case,k),play)
                if case[1] is None:
                    m = dict(seed=seed,allowed=any(t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']),**info)
                    hold = None
                else:
                    # CL854 inherited "frozen" as the name of a specific generic filter.
                    # This arm freezes the table fit, independently checked by posterior().
                    label = 'fixed_table' if k == 'frozen' else k
                    m = audit.full.measure(dict(view, role=label),info,g)
                    baseline = np.array(state['broad']['mean']).reshape(3, 8)
                    m['updates'] = sum(not np.allclose(t['readout']['weights'], baseline, rtol=0, atol=1e-10)
                                       for t in view['trace'] if t['readout'])
                    assert k != 'frozen' or m['updates'] == 0
                    m['role'] = k
                    m.update(movement={key:m[key] for key in ('actual','target')},
                             change=first,hand=base.wrist(r),readouts=count,prediction=prediction)
                    hold = audit.hold.audit(r,actuator)
                records.append((k,m,hold))
    assert actuator.returncode == 0 and next(seq,None) is None
    return records, process_time()-start


def grade(groups, waits, holds):
    d = audit.comparison.grade(groups, waits, holds, target='full')
    e = d['effects']
    own, plain = (d['motion'][k] for k in ('full','plain'))
    def better(k):
        return max(e[k][name]['net'] for name in ('pair','triple')) > 0
    tests = dict(early=e['plain']['triple']['net']>0 and e['plain']['pair']['net']>=0,
                 active=e['plain']['active']['drop_best']>0,
                 timing=better('temporal'),association=better('permuted'),
                 permission=d['tests']['plain']['permission'] and own['misses'] <= plain['misses'],
                 motion=own['motion']['actual']['jerk_per_speed'] <= plain['motion']['actual']['jerk_per_speed']
                 and own['reversals_per_s'] <= plain['reversals_per_s'],
                 settling=d['tests']['plain']['settling'])
    return dict(d, checks=tests, passed=all(tests.values()), online_early=better('frozen'))


def main():
    start = process_time()
    original = job.job.ROOT/'results.json'
    prior = json.loads(original.read_text())
    assert all(base.digest(k)==v for k,v in prior['hashes'].items())
    assert job.train() == json.loads(job.PRIOR.read_text())
    groups,waits,holds,cpu = base.collect(job.ROLES,verify,room.ROOMS)
    ids = {c[0]['seed'] for g in room.ROOMS for c,d in job.batch(g)}
    for name, dest in [('groups',groups), ('waits',waits)]:
        dest['plain'] = [r for r in prior[name]['plain'] if r['seed'] in ids]
        assert [r['seed'] for r in dest['plain']] == [r['seed'] for r in dest['full']]
    holds.extend(r for r in prior['holds'] if r['role']=='plain' and r['seed'] in ids)
    d = grade(groups,waits,holds)
    files = [Path(__file__), Path(job.__file__), Path(donor.source.__file__), donor.source.DONOR,
             Path(source.__file__), Path(source.ref.__file__), Path(source.ref.source.__file__),
             Path('scripts/continual/motion_prior.cjs'),Path('scripts/continual/rebound_power.cjs'),
             ROOT/'PROTOCOL.md', job.PRIOR, original, *[job.path(g) for g in room.ROOMS]]
    report = dict(d,groups=groups,waits=waits,holds=holds,
                  hashes={str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')
    print(d['scores'],d['checks'])
    print('CPU',cpu+process_time()-start)


if __name__=='__main__':
    main()
