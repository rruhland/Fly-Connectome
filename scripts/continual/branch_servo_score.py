"""CL1917. Public replay and independent native receipt and motion checks."""
from pathlib import Path
from time import thread_time_ns
import json
import sys
import numpy as np

from . import branch_servo_exchange as run, branch_servo_timing as freeze, forked_intercept_transfer as past
from .branch_servo_exchange import ROOT, read, digest, pins, cpu, game

REPORT = ROOT/'results.json'


def events(r, name, side):
    return [e for e in r['events'] if e['kind'] == name and e.get('side') == side]


def check(r, build):
    frozen = r['mode'] == 'timing_first'
    mode = 'timing' if frozen else r['mode']
    actor = build(np.asarray(r['obs'][0][3]), r['obs'][0][1], mode, r['oracle'])
    times = []
    for k, ((_, x, q, ref), u) in enumerate(zip(r['obs'], r['actions'], strict=True)):
        q, ref = np.asarray(q), np.asarray(ref)
        before = thread_time_ns()
        issued = freeze.command(actor, x, q, ref) if frozen else actor.command(x, q, ref)
        elapsed = thread_time_ns()-before
        if r['mode'] == 'full' and r['amount'] and r['read'] <= k and x and x[4] < -.85 and x[1] > -1.53:
            times.append(elapsed/1000.)
        assert np.array_equal(issued, u) and abs(issued).max() <= .8
    assert actor.log == r['log']
    assert actor.choice.read == r['read'] and actor.choice.branch == r['branch']
    assert len(events(r, 'legal_return', 1)) == 1+int(r['award'])
    return actor.arm, times


def first_change(a, b):
    return next((k for k, (u, v) in enumerate(zip(a, b)) if u != v), None)


def crossing(c, plane):
    # Retrospective local projection from a scored impact, never sent to control.
    dt = (plane-c['ball'][1])/c['incoming'][1]
    return np.array([c['ball'][0]+c['incoming'][0]*dt,
                     c['ball'][2]+dt*(c['incoming'][2]-4.905*dt), 60*(c['time']+dt)])


def details(r, baseline, original, arm, shift, p):
    req, moved = r['requests'][0]
    assert req[1:] == moved[1:] and abs((abs(req[0])-abs(moved[0]))*1000-r['amount']) < 1.e-9
    for kind in ('contact', 'legal_return'):
        assert events(r, kind, -1) == events(baseline, kind, -1)
    incoming = events(r, 'legal_return', -1)
    center = np.array(events(original, 'legal_return', -1)[0]['ball'][:2])
    displacement = np.linalg.norm(center-incoming[0]['ball'][:2])*1000 if incoming else None
    diff = first_change([o[1] for o in r['obs']], [o[1] for o in original['obs']])
    move = first_change(r['actions'], baseline['actions'])
    if move is not None:
        assert diff is not None and move >= diff
    poses = arm.pose(np.array([o[2] for o in r['obs']]))
    gap, k = min((np.linalg.norm(np.array(o[1][:3])-poses[k, :3]-shift), k)
                 for k, o in enumerate(r['obs']) if o[1] and o[1][4] < -.85 and o[1][1] < -1.)
    actual = events(r, 'contact', 1)
    c = actual[0] if actual else None
    u = c['step']-r['start'] if c else k
    pose = poses[u]
    phase = next((z for z in reversed(r['log']) if z[0] <= u), None)
    radius = np.linalg.norm(np.array(c['location'])-c['racket'])*1000 if c else None
    landing = events(r, 'legal_return', 1)[-1]['ball'][:2] if r['award'] else None
    point = next((e['reason'] for e in r['events'] if e['kind'] == 'point'), None)
    leave = next((e['velocity'] for e in r['events']
                  if e.get('collider') == 'learner_racket' and e['kind'] == 'separation'), None)
    truth = None
    if c and original['branch'] == r['branch']:
        old = events(original, 'contact', 1)[0]
        truth = (crossing(c, p.plane)-crossing(old, p.plane)).tolist()
    revisions = {str(k): z[1] for k, z in enumerate(r['log']) if k in (0, 5, 10)}
    if phase:
        revisions['last'] = phase[1]
    return dict(fault=point, exit=leave, projected_change=truth, estimates=revisions, amount=r['amount'], alternate=r['alternate'], branch=r['branch'], mode=r['mode'],
                legal=bool(incoming), displacement_mm=displacement, cue=diff, moved=move,
                hit=u if c else None, win=r['award'], radius_mm=radius, landing=landing,
                closest_tick=k, closest_visible_mm=gap*1000, at_tick=u, delay=phase[2] if phase else 0.,
                translation_mm=((pose[:3]-p.pose[:3])*1000).tolist(),
                normal_deg=float(np.degrees(np.arccos(np.clip(pose[3:]@p.pose[3:], -1, 1)))))


def audit(files):
    data = read(run.OUT)
    assert all(digest(k) == h for k, h in data['pins'].items())
    _, build, branches, beta = run.teach(files)
    assert beta.tolist() == data['beta']
    shift = np.load(run.SHIFT)['shift']
    supplement = read(freeze.OUT)
    assert all(digest(k) == h for k, h in supplement['pins'].items())
    records = data['rows']+supplement['rows']
    index = {(r['amount'], r['alternate'], r['mode']): r for r in records}
    assert len(records) == len(index) == 32
    old = {a: {r['alternate']: r for r in read(path)['rows'] if r['i'] == 4}
           for a, path in ((0, game.OUT), (20, past.OUT))}
    rows, elapsed = [], []
    for r in records:
        a, b = r['amount'], r['alternate']
        original = index[0, b, 'unchanged']
        base = index[a, b, 'unchanged']
        if a in old:
            for name in ('actions', 'obs', 'events'):
                assert base[name] == old[a][b][name]
        if not a:
            assert r['actions'] == original['actions']
        if r['mode'] == 'hindsight':
            assert r['oracle'] == run.hindsight_delta(base, branches[base['branch']])
        else:
            assert r['oracle'] is None
        arm, times = check(r, build)
        elapsed.extend(times)
        rows.append(details(r, base, original, arm, shift, branches[r['branch']]))
    return dict(rows=rows, reissued=sum(len(r['actions']) for r in records),
                active_observations=len(elapsed), command_cpu_us=np.percentile(elapsed, [50, 95, 100]).tolist(),
                exchange_cpu=data['cpu'], supplement_cpu=supplement['cpu'])


def main():
    files = {Path(__file__), run.OUT, freeze.OUT, past.OUT}
    out = audit(files)
    out.update(pins=pins(files), scoring=cpu())
    with REPORT.open('x') as f:
        json.dump(out, f, indent=2)
        f.write('\n')
    print(out['reissued'], out['command_cpu_us'])
    for r in out['rows']:
        print(r['amount'], int(r['alternate']), r['mode'], r['cue'], r['moved'], r['hit'],
              int(r['win']), round(r['delay'], 1), round(r['closest_visible_mm']),
              np.round(r['translation_mm']), round(r['normal_deg'], 1), round(r['displacement_mm'] or 0))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
