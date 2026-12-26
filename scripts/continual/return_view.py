"""CL1564. Predict the lateral image coordinate from a strictly available prefix."""
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import gzip
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from . import desk_landmarks as lens, release_learning as cpu

ROOT = Path('artifacts/cl1564_return_view')
STAGES = ('grant', 'rise', 'next')
STREAMS = {
    'trainA':'cl1442_renew_motion/cl1420/vision/local/part-',
    'trainB':'cl1442_renew_motion/cl1434/vision/local/part-',
    'separate':'cl1410_free_drop/vision/local/part-',
    'fixed':'cl1555_flight_switch/constant-zero-',
    'combined':'cl1555_flight_switch/both-zero-',
    'even':'cl1546_desk_span/uniform-instant-',
    'locked':'cl1546_desk_span/locked-instant-',
}


def real(pins):
    source = lens.DESK
    raw = subprocess.check_output(['git', 'show', source])
    pins[source] = sha256(raw).hexdigest()
    groups = {i: [] for i in range(51,59)}
    for d in csv.DictReader(raw.decode().splitlines()):
        groups[int(d['id'])].append(lens.Mark(
            float(d['frame_ms']), float(d['read_ms']),
            *(float(d[k]) if d[k] else None for k in ('gap_r','dx_r'))))
    return groups


def frames(row):
    """Scale at the first stable held sequence. Never use the moving ball's size."""
    d = row['detections']
    start = next((v['gate']['read'] for v in d if v['gate']['verified']), None)
    if start is None:
        return [], None
    held = []
    for v in d:
        if v['gate']['read'] >= start or len(held) == 5:
            break
        if v['face'] and v['ball']:
            held.append(v['ball'][2])
        else:
            held.clear()
    if len(held) < 5 or min(held) <= 0:
        return [], None
    scale = median(held)
    marks = []
    for v in d:
        f, b, t = v['face'], v['ball'], v['gate']
        gap, dx = ((f[1]-b[1])/scale, (b[0]-f[0])/scale) if f and b else (None, None)
        marks.append(lens.Mark(1000*(t['stamp']-start), 1000*(t['read']-start), gap, dx))
    assert [p for p in marks if p.read >= 0] == lens.sim_marks(d)
    return marks, start


def good(p):
    return p.gap is not None and p.dx is not None


def detect(marks):
    """First three valid post-activation marks confirming a local minimum."""
    seen = []
    for i, p in enumerate(marks):
        if p.read < 0 or not good(p):
            continue
        seen.append(i)
        if len(seen) >= 3 and marks[seen[-2]].gap < min(3.8, p.gap, marks[seen[-3]].gap):
            return seen[-2], i
    return None


def feature(marks, stage):
    start = next((i for i,p in enumerate(marks) if p.read >= 0), None)
    if start is None or start < 2 or not all(good(p) for p in marks[start-2:start+1]):
        return None
    a, b, c = marks[start-2:start+1]
    if not 0 < c.frame-a.frame <= 100:
        return None
    dx = c.dx-a.dx
    values = [1., c.dx, (c.gap-10)/2, 4*dx, c.gap-a.gap, 4*(c.dx-2*b.dx+a.dx)]
    if stage == 'grant':
        return start, values, dx/2
    assert stage in ('rise','next')
    event = detect(marks)
    if event is None:
        return None
    i, j = event
    k = i+1 if stage == 'rise' else i+2
    if j != i+1 or k >= len(marks) or not all(good(p) for p in marks[i-1:k+1]):
        return None
    lo, left, now = marks[i], marks[i-1], marks[k]
    if not 0 < now.frame-left.frame <= 140:
        return None
    delta = now.dx-lo.dx
    values += [lo.dx, lo.gap-2, 2*(lo.dx-left.dx), lo.gap-left.gap, 2*delta, now.gap-lo.gap]
    if k == i+2:
        values += [2*(now.dx-marks[i+1].dx), now.gap-marks[i+1].gap]
    return k, values, delta/(k-i)


def example(key, marks, second=None):
    # A future-independent readout and a distinct label builder.
    out = dict(seed=key, n=len(marks), stages={})
    event = detect(marks)
    target = event[0]+5 if event is not None else len(marks)
    pair = lens.landmarks([p for p in marks if p.read >= 0])
    second_low = next((p for p in marks if pair and p.frame == pair['second_ms']), None)
    if target < len(marks) and good(marks[target]):
        out['label'] = asdict(marks[target])
    for stage in STAGES:
        q = feature(marks,stage)
        if q is None:
            continue
        j, values, rate = q
        assert feature(marks[:j+1],stage)==q
        assert all(p.frame <= p.read+1.e-7 for p in marks[:j+1])
        if 'label' in out:
            assert marks[j].read < marks[target].read
        out['stages'][stage] = dict(x=values, y=marks[j].dx, read=marks[j].read,
            linear=marks[j].dx + rate*({'grant':9,'rise':4,'next':3}[stage]),
            physical_ms=None if second is None else second-marks[j].read,
            low=second_low.dx if second_low and second_low.read > marks[j].read else None)
    return out


def collect(pins):
    data = {}
    for name, prefix in STREAMS.items():
        groups = data[name] = []
        for g in range(4):
            path = ROOT.parent/f'{prefix}{g}.json.gz'
            pins[str(path)] = cpu.digest(path)
            batch = []
            for r in json.loads(gzip.decompress(path.read_bytes())):
                if r['level'] is None:
                    continue
                marks, start = frames(r)
                t = None
                if start is not None and len(r['contacts'])>=2:
                    t = 1000*(r['contacts'][1]['time']-start)
                batch.append(example(r['seed'],marks,t))
            groups.append(batch)
    data['desk'] = [[example(k,marks) for k,marks in real(pins).items()]]
    return data


def fit(train,stage):
    x, y = [], []
    for r in train:
        v = r['stages'].get(stage)
        if v and 'label' in r:
            x.append(v['x'])
            y.append(r['label']['dx']-v['y'])
    x, y = np.asarray(x), np.asarray(y)
    scale = x.std(0).clip(.1)
    scale[0] = 1
    x = x/scale
    reg = 3*np.eye(x.shape[1])
    reg[0,0] = 0
    w = np.linalg.solve(x.T@x+reg,x.T@y)/scale
    return dict(n=len(y), w=w.tolist())


def forecast(group,weights,stage):
    """Predict first. Observe the completed outcome before the next offer."""
    total = residual = 0.
    n = 0
    for r in group:
        v = r['stages'].get(stage)
        if not v:
            continue
        current = v['y']
        frozen = current+float(np.dot(weights['w'],v['x']))
        shift = residual/(1+n)
        v.update(n=n, predictions=dict(hold=current, linear=v['linear'], mean=current+total/(1+n),
                frozen=frozen, online=frozen+shift, reverse=frozen-shift))
        if 'label' in r:
            y = r['label']['dx']
            total += y-current
            residual += y-frozen
            n += 1


def report(group,stage,label='target',matched=False):
    usable = []
    for r in group:
        if matched and (len(r['stages'])!=3 or 'label' not in r):
            continue
        v = r['stages'].get(stage)
        if v is None:
            continue
        y = r.get('label',{}).get('dx') if label=='target' else v['low']
        if y is not None:
            usable.append((v,y))
    if not usable:
        return dict(n=0)
    delta = [v['physical_ms'] for v,_ in usable if v['physical_ms'] is not None]
    stats = {}
    for k in usable[0][0]['predictions']:
        err = [abs(v['predictions'][k]-y) for v,y in usable]
        sign = [int(v['predictions'][k]*y>0) for v,y in usable if abs(y)>1]
        later = [e for e,(v,y) in zip(err,usable,strict=True) if v['n']]
        stats[k] = dict(mae=float(np.mean(err)), correct=sum(sign), side=len(sign),
                        later=float(np.mean(later)) if later else None)
    return dict(n=len(usable),later=sum(bool(v['n']) for v,_ in usable),
                lead_ms=median(delta) if delta else None, physical=len(delta),
                early=sum(x>=100-1.e-7 for x in delta), stats=stats)


def main():
    pins = {str(p.resolve().relative_to(Path.cwd())):cpu.digest(p)
            for p in [Path(__file__), Path(cpu.__file__), Path(lens.__file__), ROOT/'PROTOCOL.md']}
    data = collect(pins)
    train = [r for name in ('trainA','trainB') for g in data[name] for r in g]
    weights = {s:fit(train,s) for s in STAGES}
    stats = {}
    for name, groups in data.items():
        rows = sum(groups, [])
        out = stats[name] = dict(n=len(rows), tracked=sum(bool(r['n']) for r in rows))
        for s in STAGES:
            for g in groups:
                forecast(g,weights[s],s)
            out[s] = dict(all=report(rows,s), matched=report(rows,s,matched=True),
                          low=report(rows,s,label='low'))
            d = out[s]['matched']
            print(name,s,out[s]['all']['n'],d['n'],d.get('lead_ms'),
                  [round(v['mae'],2) for v in d.get('stats',{}).values()])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(pins=pins,weights=weights,stats=stats,rows=data,cpu=cpu.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
