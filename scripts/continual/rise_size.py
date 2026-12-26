"""CL1578. Predict the second image low using the first rising mark."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess

import numpy as np

from . import return_view as view

ROOT = Path('artifacts/cl1578_rise_size')
STREAMS = {k: view.STREAMS[k] for k in ('trainA', 'trainB', 'even', 'locked', 'separate')}
STREAMS['mixed'] = 'cl1570_settle_credit/base-'
PREDICTIONS = ('position', 'size', 'position_update', 'size_update', 'size_wrong',
               'cold', 'fixed', 'ballistic')


def evidence(marks, radii):
    """Seal the estimate at the first confirmed low on the side camera."""
    event = view.feature(marks, 'rise')
    if event is None:
        return None
    k, x, _ = event
    if len(radii) != len(marks) or any(p.frame > p.read+1.e-7 for p in marks[:k+1]):
        raise ValueError('Unaligned or unavailable camera marks')
    incoming = [r for r, p in zip(radii[:k-1], marks[:k-1]) if p.read >= 0 and r is not None]
    triplet = radii[k-2:k+1]
    if not incoming or None in triplet:
        return None
    ratio = (triplet[-1]-1.) / max(.1, max(incoming)-1.)
    low, rise = marks[k-1:k+1]
    dt = rise.frame-low.frame
    if dt <= 0:
        raise ValueError('Unordered frames')
    return dict(end=k, at=rise.read, first=low.frame, position=x, size=x+triplet+[ratio],
                ballistic=dt+2*(rise.gap-low.gap)/dt*20000/9.81)


def example(key, marks, radii, *, physical=None, desk=False):
    r = dict(key=key)
    e = evidence(marks, radii)
    pair = view.lens.landmarks([m for m in marks if m.read >= 0])
    if pair:
        r['target'] = pair['interval_ms']
    if e is None:
        return r
    cut = e['end']+1
    assert evidence(marks[:cut], radii[:cut]) == e
    r['evidence'] = e
    if pair:
        assert pair['first_ms'] == e['first']
        assert next(m for m in marks if m.frame == pair['second_ms']).read > e['at']
        if desk:
            r['lead'] = {str(lag): pair['second_ms']-e['at']-lag for lag in (10, 40, 70)}
    if physical is not None:
        r['lead'] = {'sim': physical-e['at']}
    return r


def desk(pins):
    name = view.lens.DESK
    raw = subprocess.check_output(['git', 'show', name])
    pins[name] = sha256(raw).hexdigest()
    radii = {i: [] for i in range(51, 59)}
    for v in csv.DictReader(raw.decode().splitlines()):
        size = v['ball_radius_ratio']
        radii[int(v['id'])].append(float(size) if size else None)
    return [example(i, marks, radii[i], desk=True) for i, marks in view.real(pins).items()]


def simulated(row):
    marks, start = view.frames(row)
    if not marks:
        return dict(key=row['seed'])
    held = []
    for d in row['detections']:
        if d['gate']['read'] >= start or len(held) == 5:
            break
        if d['face'] and d['ball']:
            held.append(d['ball'][2])
        else:
            held.clear()
    assert len(held) == 5 and min(held) > 0
    scale = median(held)
    radii = [d['ball'][2]/scale if d['ball'] else None for d in row['detections']]
    physical = (1000*(row['contacts'][1]['time']-start) if len(row['contacts']) >= 2 else None)
    return example(row['seed'], marks, radii, physical=physical)


def collect(pins):
    data = {'desk': [desk(pins)]}
    for name, prefix in STREAMS.items():
        groups = data[name] = []
        for g in range(4):
            path = ROOT.parent/f'{prefix}{g}.json.gz'
            pins[str(path)] = view.cpu.digest(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))
            groups.append([simulated(r) for r in rows if r['level'] is not None])
    train = {r['key'] for k in ('trainA', 'trainB') for batch in data[k] for r in batch}
    assert all(train.isdisjoint(r['key'] for batch in groups for r in batch)
               for k, groups in data.items() if not k.startswith('train'))
    return data


def usable(r):
    return 'target' in r and 'evidence' in r


def fit(rows, key):
    examples = [r for r in rows if usable(r)]
    x = np.array([r['evidence'][key] for r in examples])
    y = np.array([r['target'] for r in examples])
    scale = x.std(0).clip(.1)
    scale[0] = 1.
    a = x/scale
    reg = 3*np.eye(x.shape[1])
    reg[0, 0] = 0.
    return (np.linalg.solve(a.T@a+reg, a.T@y)/scale).tolist()


def replay(group, weights):
    """Observe the interval after forecasting. Reset between sessions."""
    residual = dict.fromkeys(weights, 0.)
    n, total = 0, 250.
    for r in group:
        if 'evidence' not in r:
            continue
        e = r['evidence']
        p = {k: float(np.dot(w, e[k])) for k, w in weights.items()}
        p.update({k+'_update': p[k]+residual[k]/(n+1) for k in weights})
        p.update(size_wrong=p['size']-residual['size']/(n+1), cold=total/(1+n),
                 fixed=250., ballistic=e['ballistic'])
        r.update(predictions=p, n=n)
        if 'target' in r:
            for k in weights:
                residual[k] += r['target']-p[k]
            n += 1
            total += r['target']


def error(r, k):
    return abs(r['target']-r['predictions'][k])


def compare(groups, player, ref):
    """Positive numbers mean lower absolute error for the candidate."""
    pairs = [[error(r, ref)-error(r, player) for r in g if usable(r)] for g in groups]
    all_deltas = sum(pairs, [])
    return dict(gain=sum(all_deltas), omit_best=sum(all_deltas)-max(sum(g) for g in pairs),
                wins=sum(d > 1.e-7 for d in all_deltas), losses=sum(d < -1.e-7 for d in all_deltas))


def stats(groups, *, measured):
    rows = sum(groups, [])
    ok = [r for r in rows if usable(r)]
    lead = {}
    for key in (('10', '40', '70') if measured else ('sim',)):
        d = [r['lead'][key] for r in ok if 'lead' in r]
        lead[key] = dict(n=len(d), by100=sum(v >= 100.-1.e-7 for v in d),
                         median=median(d) if d else None)
    summary = {}
    for label, keep in (('first', lambda r: not r['n']), ('later', lambda r: r['n']),
                        ('all', lambda r: True)):
        subset = [r for r in ok if keep(r)]
        summary[label] = dict(n=len(subset),
            mae={k: mean(error(r, k) for r in subset) for k in PREDICTIONS} if subset else {})
    contrasts = {}
    blocks = [[r] for r in rows] if measured else groups
    for player, ref in (('size', 'position'), ('size_update', 'position_update'),
                        ('size', 'ballistic'), ('size_update', 'ballistic'),
                        ('size_update', 'size'), ('size_update', 'cold')):
        contrasts[player+'_vs_'+ref] = compare(blocks, player, ref)
    return dict(n=len(rows), evidence=sum('evidence' in r for r in rows),
                pairs=sum('target' in r for r in rows), lead=lead, contrasts=contrasts, **summary)


def report():
    files = [Path(__file__), Path(view.__file__), Path(view.cpu.__file__),
             Path(view.lens.__file__), ROOT/'PROTOCOL.md']
    pins = {str(p.resolve().relative_to(Path.cwd())): view.cpu.digest(p) for p in files}
    data = collect(pins)
    training = sum(data.pop('trainA')+data.pop('trainB'), [])
    w = {k: fit(training, k) for k in ('position', 'size')}
    output = {}
    for name, groups in data.items():
        for group in groups:
            replay(group, w)
        output[name] = stats(groups, measured=name == 'desk')
    return dict(pins=pins, weights=w, train=dict(n=len(training), seen=sum(map(usable, training))),
                stats=output, rows=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    path = ROOT/'results.json.gz'
    result = report()
    if args.record:
        with path.open('xb') as f:
            payload = json.dumps(result, allow_nan=False, separators=(',', ':'))
            f.write(gzip.compress(payload.encode(), mtime=0))
    else:
        assert result == json.loads(gzip.decompress(path.read_bytes()))
    print('CPU seconds', view.cpu.cpu(), 'training', result['train'])
    print('MAE', *PREDICTIONS)
    for name, s in result['stats'].items():
        print(name, s['n'], s['evidence'], s['pairs'], s['lead'])
        for key in ('first', 'later', 'all'):
            print(key, s[key]['n'], *(round(v, 2) for v in s[key]['mae'].values()))
        print(s['contrasts']['size_vs_position'], s['contrasts']['size_update_vs_position_update'])


if __name__ == '__main__':
    main()
