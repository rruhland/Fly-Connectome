"""CL1590. Compare overlapping first flights with and without similar lift."""
import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean, median
import subprocess

import numpy as np

from . import arm_profile as arm, ready_return, moving_low_score as prior
from .moving_low_score import size, desk_energy

ROOT = Path('artifacts/cl1590_matched_opening')
STEP = 360./4096
GRAVITY = ROOT.parent/'cl666_motion_frame/results.json'
LEV = desk_energy.LEVER
MODES = ('following', 'approach', 'through_due')


def project(levels, response):
    """CL1432 response to the first six pitch targets in degrees."""
    # Summing predicted increments over time convolves levels with FIR taps.
    if levels.shape != (6, 3):
        raise ValueError('Expected six pitch targets')
    taps = np.asarray(response).reshape(3, 8)[:, :6]
    travel = np.sum(levels[::-1].T*taps, axis=1)
    return float(travel@LEV)


def bounded(delta, u, origin):
    """CL1528 braking room in each direction, including the Ready offset."""
    def cap(d):
        return np.minimum(8, np.minimum(d, (d+4)//2))
    return np.clip(delta, -cap(np.minimum(34+u, 34+origin+u)),
                   cap(np.minimum(34-u, 34-origin-u)))


def commands(motor, approach, following, speed, body, origin, mode):
    """Activation-time projection at fixed body response, without revisions."""
    if mode not in MODES:
        raise ValueError('Unknown horizon')
    n = np.zeros(3)
    u = v = n
    tape = []
    for j in range(6):
        use = mode == 'approach' or (mode == 'through_due' and j <= max(0, int(np.ceil(approach))))
        h = (approach if use else following)-j
        delta, _ = motor.propose(h, .55, speed, body, n, u, v, .62)
        v = bounded(delta, u, origin)
        u = u+v
        assert np.all(abs(u+origin) <= 34) and np.all(abs(u) <= 34)
        tape.append(u)
    return np.array(tape)*STEP


def movement(levels, responses):
    changes = np.diff(levels, axis=0, prepend=np.zeros((1, 3)))/STEP
    accel = np.diff(changes, axis=0, prepend=np.zeros((1, 3)))
    turns = 0
    for x in changes.T:
        active = np.flatnonzero(abs(x) > .5)
        turns += sum(int(b-a <= 3 and x[b]*x[a] < 0) for a, b in zip(active, active[1:]))
    return dict(projected={k: project(levels, w) for k, w in responses.items()},
                first=float(levels[0]@LEV), peak_step=float(abs(changes).max()),
                initial_counts=float(abs(changes[0]).max()), peak_change=float(abs(accel).max()),
                rapid=turns, counts=np.rint(levels/STEP).astype(int).tolist())


def describe(key, marks, trace, responses):
    t, commands_deg, enc = [np.asarray(v) for v in zip(*trace)]
    assert t[0] == 0 and t[-1] >= 200 and not enc[0].any()
    pair = size.view.lens.landmarks([m for m in marks if m.read >= 0])
    result = dict(key=key, flight=pair, actual=movement(commands_deg[:6], responses))
    for deadline in (100, 200):
        result[f'enc{deadline}'] = float(np.interp(deadline, t, enc@LEV))
        # Hold the most recent target chosen strictly before the deadline.
        j = np.flatnonzero(t < deadline-1.e-7)[-1]
        result[f'cmd{deadline}'] = float(commands_deg[j]@LEV)
    return result


def recording(pins):
    raw = subprocess.check_output(['git', 'show', arm.logs.SOURCE])
    pins[arm.logs.SOURCE] = sha256(raw).hexdigest()
    tapes = list(arm.logs.read(StringIO(raw.decode())))
    assert [k for k, _ in tapes] == [str(i) for i in range(41, 59)]
    history = arm.Profile()
    responses = dict(table=history.model.w.copy())
    for _, tape in tapes[:10]:
        history.follow(tape)
    responses['earlier'] = history.model.w.copy()
    marks = size.view.real(pins)
    desk = [describe(int(k), marks[int(k)], tape, responses) for k, tape in tapes[10:]]
    return desk, responses


def simulated(r, motor, gravity, responses):
    active = [p for p in r['trace'] if p['started']]
    if not active:
        return dict(key=r['seed'], flight=None)
    markers, start = size.view.frames(r)
    first = active[0]
    origin = np.array(r['prefix']['origin'][1:4])
    trace = [(1000*(t['obs']['now']-start), t['issued'][1:4]-origin,
              np.subtract(t['encoder'], first['encoder'])) for t in active]
    row = describe(r['seed'], markers, trace, responses)
    request = first['effect']['request']
    approach = 30*(request['time']-start-.5)
    speed = -request['incoming']
    following = approach+30*2*.55*speed/gravity
    assert abs(following-first['choice']['originalH']) < 1.e-8
    for mode in MODES:
        levels = commands(motor, approach, following, speed, r['local_body'], origin/STEP, mode)
        if mode == 'following':
            np.testing.assert_array_equal(levels[0], trace[0][1])
        row[mode] = movement(levels, responses)
        assert row[mode]['peak_step'] <= 8 and row[mode]['peak_change'] <= 7
    return row


def match(a, b):
    if not a or not b:
        return False
    return (abs(a['interval_ms']-b['interval_ms']) <= 32+1.e-7 and
            abs(a['rise_r']-b['rise_r']) <= 1+1.e-7 and
            abs(a['drift_r']-b['drift_r']) <= 1+1.e-7)


def motion(rows, name='actual'):
    active = [r for r in rows if name in r]
    stats = dict(n=len(active), raises=sum(r[name]['first'] > 0 for r in active),
                 rapid=sum(r[name]['rapid'] for r in active),
                 first=median(r[name]['first'] for r in active),
                 max_step=max(r[name]['peak_step'] for r in active),
                 max_change=max(r[name]['peak_change'] for r in active))
    for k in ('table', 'earlier'):
        stats[k] = median(r[name]['projected'][k] for r in active)
        if name == 'actual':
            stats[k+'_error'] = median(abs(r[name]['projected'][k]-r['enc200']) for r in active)
    if name == 'actual':
        for k in ('enc100', 'enc200', 'cmd100', 'cmd200'):
            stats[k] = median(r[k] for r in active)
    return stats


def overlap(desk, rows):
    links = [(a, b) for a in desk for b in rows if match(a['flight'], b['flight'])]
    def summarize(pairs):
        return dict(pairs=len(pairs), offers=len({b['key'] for _, b in pairs}),
                    desk=sorted({a['key'] for a, _ in pairs}))
    def timing(values):
        use = {r['key']: r['signed'] for r in values if 'signed' in r}
        return dict(n=len(use), signed=mean(use.values()) if use else None,
                    mae=mean(abs(x) for x in use.values()) if use else None)
    result = dict(visual=summarize(links), links=[[a['key'], b['key']] for a,b in links],
                  measured=summarize([(a,b) for a,b in links if abs(a['enc200']-b['enc200']) <= 5]),
                  recorded=timing(a for a,_ in links), simulated=timing(b for _,b in links))
    for mode in MODES:
        result[mode] = summarize([(a,b) for a,b in links
            if all(abs(a['enc200']-y) <= 5 for y in b[mode]['projected'].values())])
    return result


def report():
    saved = prior.ROOT/'results.json.gz'
    script = Path(__file__)
    files = [script, ROOT/'PROTOCOL.md', saved, GRAVITY, arm.PRIOR, ready_return.POLICY,
             script.with_name('cross_axis.py'), script.with_name('ready_feedback.py'),
             script.with_name('stopping_room.py')]
    files += [Path(module.__file__) for module in (size, size.view, size.view.lens, size.view.cpu,
             prior, ready_return, arm, arm.logs, desk_energy)]
    pins = {str(f.resolve().relative_to(Path.cwd())): size.view.cpu.digest(f) for f in files}
    previous = prior.read(saved)
    desk, responses = recording(pins)
    historical = ROOT.parent/'cl1432_opening_phase/results.json'
    pins[str(historical)] = size.view.cpu.digest(historical)
    for old, new in zip(json.loads(historical.read_bytes())['desk'], desk, strict=True):
        assert int(old['id']) == new['key']
        assert new['actual']['projected'] == dict(table=old['prefix']['table'],
                                                  earlier=old['prefix']['desk'])
    motor = ready_return.Motor()
    gravity = -json.loads(GRAVITY.read_bytes())['symmetric'][0][3]
    rows = {'desk': desk}
    stats = {}
    for name in ('desk', 'even', 'locked', 'mixed'):
        panel = rows.setdefault(name, [])
        if name != 'desk':
            for g in range(4):
                path = ROOT.parent/f'{size.STREAMS[name]}{g}.json.gz'
                pins[str(path)] = size.view.cpu.digest(path)
                assert pins[str(path)] == previous['pins'][str(path)]
                panel.extend(simulated(r, motor, gravity, responses) for r in prior.read(path)
                             if r['level'] is not None)
        for a, b in zip(panel, sum(previous['rows'][name], []), strict=True):
            assert a['key'] == b['key']
            if b['eligible']:
                assert a['flight']['interval_ms'] == b['target']
                a['signed'] = b['predictions']['full']-b['target']
        summary = stats[name] = dict(n=len(panel), pairs=sum(bool(r['flight']) for r in panel),
                                     actual=motion(panel))
        if name != 'desk':
            summary.update({k: motion(panel, k) for k in MODES})
            summary['overlap'] = overlap(desk, panel)
    return dict(pins=pins, rows=rows, stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    path = ROOT/'results.json.gz'
    args = parser.parse_args()
    result = report()
    if args.record:
        import gzip
        with path.open('xb') as f:
            f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    else:
        assert result == prior.read(path)
    print('CPU', size.view.cpu.cpu())
    for name, row in result['stats'].items():
        print(name, row)


if __name__ == '__main__':
    main()
