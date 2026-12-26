"""CL1432. No hardware or simulator execution. Grade archived starts only."""
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time

import numpy as np

from . import arm_profile as arm, desk_landmarks as eye, opening_phase as tool, ready_return
from .opening_phase import STEP

ROOT = Path('artifacts/cl1432_opening_phase')
SIM = ROOT.parent / 'cl1420_as_placed' / 'vision' / 'local'
GRAVITY = ROOT.parent / 'cl666_motion_frame' / 'results.json'
REAL = arm.logs.SOURCE.split(':')[0]


def summarize(values):
    v = [float(x) for x in values if x is not None]
    return dict(n=len(v), median=median(v) if v else None,
                positive=sum(x>0 for x in v), negative=sum(x<0 for x in v))


def summary(rows):
    out = {k:summarize(r[k] for r in rows) for k in ('first_lift', 'max_first')}
    out['onset'] = {k:summarize(r['onset'][k] for r in rows) for k in rows[0]['onset']}
    out['prefix'] = {k:summarize(r['prefix'][k] for r in rows) for k in rows[0]['prefix']}
    for name in ('table', 'desk'):
        out['prefix'][name+'_error'] = summarize(
            abs(r['prefix'][name]-r['prefix']['encoder']) for r in rows)
    for name in ('first', 'second'):
        found = [r['lows'][name] for r in rows if name in r['lows']]
        result = out[name] = dict(seen=len(found), confirmed=summarize(r['confirmed'] for r in found))
        for lag in tool.LAGS:
            available = [r['samples'][str(lag)] for r in found if r['samples'][str(lag)]]
            result[str(lag)] = {k:summarize(r[k] for r in available)
                                for k in ('at', 'target', 'acknowledged', 'encoder', 'speed')}
    return out


def simulated(r, motor, gravity, responses):
    active = [p for p in r['trace'] if p['started']]
    if not active:
        return None
    opening = active[0]
    start = opening['obs']['now']
    ref = np.array(r['prefix']['origin'][1:4])
    tape = [(1000*(p['obs']['now']-start), p['issued'][1:4]-ref,
             np.subtract(p['encoder'], opening['encoder'])) for p in active]
    gate = next(d['gate']['read'] for d in r['detections'] if d['gate']['verified'])
    assert abs(gate-start) < 1.e-10
    result = tool.analyze(tape, eye.sim_marks(r['detections']), responses)
    # Effect timestamps include the half-second pre-activation camera buffer.
    request = opening['effect']['request']
    clock_zero = r['trace'][0]['obs']['now']
    assert clock_zero == -.5
    approach = request['time'] + clock_zero - start
    pair = tool.horizons(motor, approach, -request['incoming'], r['local_body'], ref/STEP, gravity)
    choice = opening['choice']
    assert choice['period'] is None and choice['ratio']==.55
    assert abs(pair['following']['blend'] - choice['blend']) < 1.e-10
    # The observer can carry a different opening ratio. The motor cancels
    # its time contribution until a current rebound becomes available.
    o = opening['opening']
    projected = o['time'] + 2*(o['rise']/o['ratio'])*(.55-o['ratio'])/gravity
    assert abs(projected + clock_zero - start - pair['following']['ms']/1000) < 1.e-8
    assert abs(pair['following']['ms'] - choice['h']*1000/30) < 1.e-8
    np.testing.assert_array_equal(pair['following']['relative'], np.array(choice['target'])/STEP)
    np.testing.assert_array_equal(pair['following']['issued'], result['first_counts'])
    result.update(id=r['seed'], pair=pair,
                  revision=next((1000*(p['obs']['now']-start) for p in active
                                 if p['effect']['ratio'] is not None and p['effect']['n']==1), None))
    # Contact times and speeds are reserved for this separate score.
    t, command, motion = tool.series(tape)
    result['grade'] = {}
    for name, contact in zip(('first', 'second'), r['contacts'][:2]):
        at = 1000*(contact['time']-start)
        result['grade'][name] = dict(at=at, speed=1000*contact['speed'],
                                     proxy=tool.sample(t, command, motion, at))
    return result


def grade(rows):
    out = dict(revision=summarize(r['revision'] for r in rows))
    for kind in ('immediate', 'following'):
        out[kind] = {k:summarize(r['pair'][kind][k] for r in rows) for k in ('ms','lift')}
    out['flips'] = sum(r['pair']['immediate']['lift'] > 0 > r['pair']['following']['lift'] for r in rows)
    for name in ('first', 'second'):
        cohort = [r for r in rows if name in r['grade']]
        contacts = [r['grade'][name] for r in cohort]
        estimates = [c['proxy'] for c in contacts if c['proxy']]
        overlap = [r for r in cohort if name in r['lows']]
        s = out[name] = dict(at=summarize(c['at'] for c in contacts),
                             speed=summarize(c['speed'] for c in contacts),
                             after_lift=sum(r['onset']['lift_after_dip'] is not None and
                                            r['onset']['lift_after_dip'] < r['grade'][name]['at']-1.e-6
                                            for r in cohort),
                             after_revision=sum(r['revision'] is not None and
                                                r['revision'] < r['grade'][name]['at']-1.e-6
                                                for r in cohort))
        s['proxy'] = {k:summarize(c[k] for c in estimates) for k in ('target','encoder','speed')}
        s['late_confirmation'] = summarize(r['lows'][name]['confirmed']-r['grade'][name]['at']
                                            for r in overlap)
        s['timing_error'] = summarize(abs(r['lows'][name]['stamp']-40-r['grade'][name]['at'])
                                      for r in overlap)
    out['turn_before_revision'] = sum(r['onset']['lift_after_dip'] is not None and
                                      r['revision'] is not None and r['onset']['lift_after_dip'] < r['revision']-1.e-6
                                      for r in rows)
    out['turn_before_first_confirmation'] = sum(
        'first' in r['lows'] and r['onset']['lift_after_dip'] is not None and
        r['onset']['lift_after_dip'] < r['lows']['first']['confirmed']-1.e-6 for r in rows)
    return out


def recorded(key, tape, readings, frames, responses):
    def mark(row):
        return eye.Mark(float(row['frame_ms']), float(row['read_ms']),
                        *[float(row[k]) if row[k] else None for k in ('gap_r','dx_r')])
    marks = [mark(r) for r in frames if r['id']==key]
    data = [r for r in readings if r['id']==key]
    assert len(data) == len(tape) and all(
        m.read < 0 or m.read in {t[0] for t in tape} for m in marks)
    # The last duration on a retained target records the no-write path.
    ack = np.array([sum(float(r[k]) for k in ('read_ms','sense_ms','choose_ms','convert_ms','ack_ms'))
                    for r in data])
    out = tool.analyze(tape, marks, responses, ack=ack)
    _, command, encoder = tool.series(tape)
    errors = {name:abs(values - np.array([float(r[column]) for r in data])).tolist()
              for name, values, column in [('encoder', encoder, 'lift_mm'), ('target', command, 'cmd_lift_mm')]}
    return dict(out, id=key, error_mm=errors, first_ack=float(ack[0]))


def main():
    start = process_time()
    sources = {}
    for ref in (eye.DESK, arm.logs.SOURCE,
                REAL+':artifacts/real_bouncing/desk65/README.md',
                REAL+':scripts/continual/bounce_stroke8.py',
                REAL+':scripts/bouncing/joint_report.py'):
        sources[ref] = subprocess.check_output(['git', 'show', ref])
    motion = sources[arm.logs.SOURCE].decode()
    history = list(arm.logs.read(StringIO(motion)))
    assert [k for k, _ in history] == list(map(str, range(41, 59)))
    profile = arm.Profile()
    responses = dict(table=profile.model.w.copy())
    for _, tape in history[:10]:
        profile.follow(tape)
    responses['desk'] = profile.model.w.copy()
    frames = list(csv.DictReader(StringIO(sources[eye.DESK].decode())))
    readings = list(csv.DictReader(StringIO(motion)))
    archive = [recorded(k, t, readings, frames, responses) for k, t in history[10:]]
    policy = json.loads(ready_return.POLICY.read_text())
    assert policy['motor']['one'] == policy['motor']['pair']
    motor = ready_return.Motor()
    gravity = -json.loads(GRAVITY.read_text())['symmetric'][0][3]
    files = {Path(__file__), ROOT/'PROTOCOL.md', GRAVITY, ready_return.POLICY, arm.PRIOR}
    for name in ('arm_profile.py', 'hold_forecast.py', 'desk_landmarks.py', 'return_spot.py',
                 'opening_phase.py', 'opening_replay.py', 'cross_axis.py', 'ready_return.py',
                 'ready_feedback.py', 'as_placed.py', 'free_drop.py', 'next_flight.py',
                 'next_flight.cjs', 'early_request.cjs', 'execution_memory.cjs',
                 'local_pitch.py', 'return_play.py', 'lift_choice.cjs', 'delayed_contacts.cjs',
                 'lag_probe.cjs', 'observed_power.py', 'arc_crossing.py', 'ready_report.py',
                 'paddle_future.py', 'fixed_handle.py', 'steady_grip.py',
                 'still_start.py', 'wrist_start.py', 'untouched.py'):
        files.add(Path(__file__).with_name(name))
    simulation, inactive = [], []
    for g in range(4):
        path = SIM / f'part-{g}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            batch = json.load(f)
        for r in batch:
            result = simulated(r, motor, gravity, responses)
            if result:
                simulation.append(result)
            else:
                inactive.append(r['seed'])
    assert len(simulation) == 32 and len(inactive) == 4
    extra = {k:summarize(x for r in archive for x in r['error_mm'][k]) for k in ('encoder','target')}
    extra['ack_ms'] = summarize(r['first_ack'] for r in archive)
    stats = dict(desk=summary(archive), sim=summary(simulation), grade=grade(simulation), checks=extra)
    data = dict(desk=archive, sim=simulation, inactive=inactive, summary=stats, cpu=process_time()-start,
                sources={ref:sha256(data).hexdigest() for ref,data in sources.items()},
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(data, sort_keys=True, allow_nan=False)+'\n')
    print(stats['grade'], stats['checks'], data['cpu'])


if __name__ == '__main__':
    main()
