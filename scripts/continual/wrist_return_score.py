"""CL861. Reissue from detections, check the wrist stream and score all flights."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import wrist_return as job, response_recall_score as audit, host_delivery_score as timing

run, sim = job.run, job.sim
digest = lambda p: sha256(Path(p).read_bytes()).hexdigest()


def hands(row):
    marks = iter(row['detections'])
    previous = -np.inf
    for t in row['trace']:
        current = []
        for _ in t['obs']['samples']:
            d = next(marks)
            assert d['gate']['read'] == t['obs']['now']
            w = d['wrist']
            if w:
                assert previous <= w['stamp'] <= t['obs']['now']
                previous = w['stamp']
            current.append(w)
        assert t['obs']['hand'] == current
    assert next(marks, None) is None


def wrist(row):
    requests = [t for t in row['trace'] if t['across']['ask'] is not None]
    for t in requests:
        assert t['started'] and not t['stopped']
        assert 0 <= t['obs']['now']-t['across']['view']['last']['t'] <= .085
    u = np.asarray([t['issued'][4] for t in row['trace']])
    n = [h['outgoing'][0] for h in row['contacts']]
    return dict(first=requests[0]['i'] if requests else None, requests=len(requests),
                travel=float(np.abs(np.diff(u)).sum()), outward=n,
                radii=[h['radius']*1000 for h in row['contacts']])


def assess(row, case, role, g, engine, actuator, baseline):
    hands(row)
    first = audit.comparison.match(row, baseline)
    args, begin = run.arguments(case, role), run.bind(engine, g, role, [])
    if row['level'] is not None and row['end'] is None:
        # The protocol stops at 30 seconds. Keep a lower bound for a live flight.
        assert row['trace'][-1]['i'] == 899
        with patch.object(sim.motor.long_offer, 'LAST', 899):
            view, info = audit.prior.verify(row, *args, begin)
        m = audit.full.measure(view, info, g)
        early = audit.prior.audit.panel_score.audit.base.base.evaluate(
            dict(view, trace=view['trace'][:75]))
        m['movement'] = {k: early[k] for k in ('actual', 'target')}
        hold = audit.hold.audit(row, actuator)
    else:
        m, hold = audit.comparison.assess(row, args, begin, actuator, g)
    m.update(first=first, hand=wrist(row))
    return role, m, hold


def verify(g):
    start = process_time()
    data = []
    batch = job.host.jobs(g)
    seq = iter(sim.play.read(job.path(g)))
    old = sim.play.read(job.host.path(g))
    assignments = (d for case, d in batch for _ in job.ROLES)
    mech = 'alternate' if run.alternate(g) else 'original'
    cost = json.loads(job.host.CAL.read_text())["cutoff_ms"]
    with (run.view(g), patch.object(timing.face_response, "packets", lambda r: timing.packets(r, cost)),
          run.study.control.calibrated_engine(job.SCRIPT, assignments) as engine,
          subprocess.Popen(['node', str(audit.PLANT), mech], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (case, d), ref in zip(batch, old, strict=True):
            for role in job.ROLES:
                row = next(seq)
                if role == 'play':
                    baseline = row
                    job.compare(row, ref)
                timing.timing(row, cost)
                data.append(assess(row, case, role, g, engine, actuator, baseline))
    assert next(seq, None) is None and actuator.returncode == 0
    return data, process_time()-start


def matched(rows, base):
    data = []
    for r, b in zip(rows, base, strict=True):
        assert r['seed'] == b['seed']
        # End the pair at the last common contact ordinal. Include losses separately.
        a, z = r['hand'], b['hand']
        end = min(len(a['radii']), len(z['radii']))
        if end < 2:
            continue
        def compare(x, y):
            return [abs(p)-abs(q) for p, q in zip(x[1:end], y[1:end], strict=True)]
        data.append(dict(seed=r['seed'], n=end-1, radius=compare(a['radii'], z['radii']),
                         velocity=compare(a['outward'], z['outward'])))
    return dict(records=data, **{k: median(float(np.mean(r[k])) for r in data)
                                  for k in ('radius', 'velocity')})


def grade(groups, waits, holds, target='line'):
    results = audit.comparison.grade(groups, waits, holds, target=target)
    for k in ('specific', 'improved'):
        results.pop(k)
    for key, effect in results['effects'].items():
        tests = results['tests'][key]
        tests['early'] = all(effect[k]['net'] >= 0 and len(effect[k]['losses']) <= 1
                             for k in ('pair', 'triple'))
        tests['wins'] = len(effect['active']['gains']) >= 2
        tests['behavior'] = all(tests[k] for k in ('early', 'wins', 'total', 'band', 'permission'))
    results['details'] = {k: dict(requests=sum(r['hand']['requests'] for r in v),
                                  changed=sum(r['first'] is not None for r in v),
                                  center=matched(v, groups['play'])) for k, v in groups.items()}
    return results


def collect(roles, verify_fn, settings):
    groups, waits = ({k: [] for k in roles} for _ in range(2))
    holds = []
    cpu = 0.
    with ProcessPoolExecutor(4) as pool:
        for data, elapsed in pool.map(verify_fn, settings):
            cpu += elapsed
            for role, m, r in data:
                if r is None:
                    assert not m['allowed'] and not m['wrote']
                    waits[role].append(m)
                else:
                    groups[role].append(m)
                    holds.append(r)
    return groups, waits, holds, cpu


def report():
    begin = process_time()
    inputs = {Path(job.__file__), Path(__file__), job.ROOT/'PROTOCOL.md', audit.PLANT,
              Path('scripts/continual/wrist_return.cjs'), Path(job.host.__file__), Path(timing.__file__), job.host.CAL,
              Path('scripts/continual/observed_pitch.cjs'), Path(run.__file__), Path(audit.__file__),
              run.ROOT/'calibration.json.gz', Path(sim.motor.__file__)}
    assert json.loads(job.host.CAL.read_text()) == job.host.calibrate()
    inputs.update(job.path(g) for g in range(6))
    inputs.update(job.host.path(g) for g in range(6))
    groups, waits, holds, cpu = collect(job.ROLES, verify, range(6))
    results = grade(groups, waits, holds)
    print(results['scores'], results['tests'])
    out = dict(results, groups=groups, waits=waits, holds=holds,
               hashes={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in inputs})
    (job.ROOT/'results.json').write_text(json.dumps(out, separators=(',', ':'), allow_nan=False)+'\n')
    print('CPU', cpu+process_time()-begin)


if __name__ == '__main__':
    report()
