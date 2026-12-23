"""CL712. Offline joint continuity and travel during target holds, in degrees and seconds."""
import csv
import gzip
import io
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl712_motion_quality')
DESK = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/'
AXES = ('pan', 'shoulder', 'elbow', 'wrist', 'roll')
THRESHOLD = 3.


def _check(time, position):
    t, x = np.asarray(time, float), np.asarray(position, float)
    if (t.ndim != 1 or x.ndim != 2 or len(t) < 2 or len(x) != len(t)
            or not np.isfinite(t).all() or not np.isfinite(x).all() or np.any(np.diff(t) <= 0)):
        raise ValueError('Need finite joint rows at strictly increasing times')
    return t, x


def reversals(speed):
    sign = np.sign(speed[np.abs(speed) > THRESHOLD])
    return int(np.count_nonzero(np.diff(sign)))


def score(time, position, names):
    """A sample is active when any constituent velocity interval clears the threshold."""
    t, x = _check(time, position)
    if len(names) != x.shape[1] or len(set(names) | {'arm'}) != len(names)+1:
        raise ValueError('Provide one unique name per axis')
    dt = np.diff(t)
    velocity = np.diff(x, axis=0)/dt[:, None]
    counts = np.sum(np.abs(velocity) > THRESHOLD, axis=1)
    result = {}
    for i, name in enumerate((*names, 'arm')):
        vector = i == len(names)
        v = velocity if vector else velocity[:, i:i+1]
        moving = np.any(np.abs(v) > THRESHOLD, axis=1)
        active = float(dt[moving].sum())
        r = dict(seconds=float(dt.sum()), active_s=active,
                 path_deg=float(dt @ np.linalg.norm(v, axis=1)),
                 starts=int(np.sum(~moving[:-1] & moving[1:])),
                 stops=int(np.sum(moving[:-1] & ~moving[1:])),
                 reversals=sum(reversals(axis) for axis in v.T))
        if vector:
            r['concurrent'] = float(dt[counts >= 2].sum()/active) if active else None
        y, clock = v, t
        for key in ('speed', 'acceleration', 'jerk'):
            weights = np.diff(clock)
            energy = (y[moving]**2).sum(axis=1)
            r[key] = float(np.sqrt(np.average(energy, weights=weights[moving]))) if len(energy) else None
            if key != 'jerk':
                clock = (clock[1:] + clock[:-1])/2
                y = np.diff(y, axis=0)/np.diff(clock)[:, None]
                moving = moving[1:] | moving[:-1]
        r['jerk_per_speed'] = r['jerk']/r['speed'] if r['jerk'] is not None else None
        result[name] = r
    return result


def holds(time, target, actual, names):
    """Observed flat runs after a change. Never count a leading or an inferred hold."""
    t, cmd = _check(time, target)
    _, pos = _check(time, actual)
    if cmd.shape != pos.shape or cmd.shape[1] != len(names):
        raise ValueError('Incompatible joint traces')
    for j, name in enumerate(names):
        changes = np.flatnonzero(np.abs(np.diff(cmd[:, j])) > 1.e-8)+1
        for start, end in zip(changes, [*changes[1:], len(t)]):
            elapsed = t[start:end]-t[start]
            if elapsed[-1] < .1-1.e-10:
                continue
            delta = np.diff(pos[start:end, j])
            path = float(np.abs(delta).sum())
            net = float(abs(delta.sum()))
            late = elapsed[:-1] >= .1-1.e-10
            yield dict(axis=name, start_s=float(t[start]), seconds=float(elapsed[-1]),
                       path_deg=path, net_deg=net, excess_deg=max(0., path-net),
                       reversals=reversals(delta/np.diff(elapsed)),
                       late_deg=float(np.abs(delta[late]).sum()) if late.any() else None)


def trajectory(panel, role, trial, time, target, actual, performance=None, **outcomes):
    names = AXES if panel != 'desk65' else AXES[1:4]
    row = dict(panel=panel, role=role, trial=trial, performance=performance, **outcomes,
               holds=list(holds(time, target, actual, names)))
    for rate, step in ([('read', 1)] if panel == 'desk65' else [('60', 1), ('30', 2)]):
        row[rate] = {name: score(time[::step], x[::step], names)
                     for name, x in [('target', target), ('actual', actual)]}
    return row


def native():
    for panel in ('cl692', 'cl694'):
        paths = sorted((ROOT.parent/'cl709_native_labels'/panel).glob('*-*.json.gz'))
        if len(paths) != 28:
            raise ValueError(f'Incomplete {panel}')
        for path in paths:
            with gzip.open(path) as stream:
                data = json.load(stream)
            record = data['record']
            tape = record['tape']
            q = np.array([entry[1] for entry in record['history']])
            u = np.array(tape['actions'])[:, :5]
            # The audit reports rate at the action cap, 0.8. Targets and positions
            # are compared before each action. No position follows the terminal tick.
            stride = np.array(tape['motor']['target_rate_limit_rad_s'][:5])/(.8*60)
            sent = q[0]+u.cumsum(axis=0)*stride
            ticks = sent*4096/(2*np.pi)
            np.testing.assert_allclose(ticks, np.rint(ticks), atol=1.e-7, rtol=0.)
            target = np.vstack([q[0], sent[:-1]])
            paid = record['stats']['credited']
            prefix = 0
            for impact in record['proof']['impacts'][:paid]:
                if impact['face_vz'] <= .05:
                    break
                prefix += 1
            yield trajectory(panel, data['role'], path.stem, np.arange(len(q))/60,
                             np.degrees(target), np.degrees(q), prefix >= 2,
                             flights=paid, active_prefix=prefix)
    paths = sorted((ROOT.parent/'cl710_return_labels').glob('*/live-*.json.gz'))
    if len(paths) != 4:
        raise ValueError('Incomplete CL710')
    for path in paths:
        with gzip.open(path) as stream:
            data = json.load(stream)
        if len(data['games']) != 8:
            raise ValueError('Incomplete table roster')
        for i, game in enumerate(data['games']):
            for p in game['points']:
                q, target = np.array([(o[2], o[3]) for o in p['obs']]).transpose(1, 0, 2)
                paid = p['closing_count']-p['opening_count']
                yield trajectory('cl710', data['role'], [i, p['point_index']], np.arange(len(q))/60,
                                 np.degrees(target), np.degrees(q), paid > 0, returns=paid)


def desk():
    def read(name):
        raw = subprocess.check_output(['git', 'show', DESK+name+'.csv'], text=True)
        return list(csv.DictReader(io.StringIO(raw)))

    attempts = [r['id'] for r in read('attempts') if r['build'] == '8']
    samples = read('readings')
    if len(attempts) != 8:
        raise ValueError('Unexpected Desk 65 roster')
    for trial in attempts:
        readings = [r for r in samples if r['id'] == trial]
        t = np.array([float(r['read_ms']) for r in readings])/1000
        cmd, enc = [np.array([[float(r[f'{k}_{axis}_deg']) for axis in AXES[1:4]]
                              for r in readings]) for k in ('cmd', 'enc')]
        yield trajectory('desk65', 'R8', trial, t, cmd, enc)


def summarize(rows):
    """Pool exposure and counts, and median eligible per-trial RMS scores."""
    for panel, role in sorted({(r['panel'], r['role']) for r in rows}):
        group = [r for r in rows if (r['panel'], r['role']) == (panel, role)]
        for subset in (['all'] if panel == 'desk65' else ['all', 'successful']):
            selected = [r for r in group if subset == 'all' or r['performance']]
            if not selected:
                continue
            for rate in (['read'] if panel == 'desk65' else ['60', '30']):
                for signal in ('target', 'actual'):
                    for axis in selected[0][rate][signal]:
                        rr = [r[rate][signal][axis] for r in selected]
                        out = dict(panel=panel, role=role, subset=subset, trials=len(rr),
                                   rate=rate, signal=signal, axis=axis)
                        for key in ('seconds', 'active_s', 'path_deg', 'starts', 'stops', 'reversals'):
                            out[key] = sum(r[key] for r in rr)
                        out['concurrent'] = (sum(r['active_s']*(r['concurrent'] or 0.) for r in rr)
                                             /out['active_s']) if axis == 'arm' and out['active_s'] else None
                        out['jerk_trials'] = sum(r['jerk'] is not None for r in rr)
                        for key in ('speed', 'acceleration', 'jerk', 'jerk_per_speed'):
                            values = [r[key] for r in rr if r[key] is not None]
                            out[key] = float(np.median(values)) if values else None
                        yield out


def main():
    start = process_time()
    rows = [*native(), *desk()]
    payload = json.dumps(rows, allow_nan=False, separators=(',', ':')).encode()
    (ROOT/'trials.json.gz').write_bytes(gzip.compress(payload, mtime=0))
    summary = list(summarize(rows))
    with (ROOT/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys(), lineterminator='\n')
        writer.writeheader()
        for row in summary:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    print(f'{len(rows)} trajectories, {process_time()-start:.3f} CPU seconds')


if __name__ == '__main__':
    main()
