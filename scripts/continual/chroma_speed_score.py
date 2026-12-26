"""CL1582. Forecast image intervals from unaltered side-camera histories."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import chroma_speed_render as run
from .chroma_speed_render import ROOT, size

KEYS = ('position', 'size', 'raw', 'color')
ROLES = KEYS+tuple(k+'_update' for k in KEYS)+('color_wrong', 'cold', 'fixed', 'ballistic')


def add(marks, e, raw, lengths):
    """Add measurements available through the decision only."""
    k = e['end']
    if len(raw) != len(marks) or len(lengths) != len(marks):
        raise ValueError('Missing camera slot')
    detector = size.evidence(marks, raw)
    if not detector:
        return None
    assert detector['end'] == k
    incoming = [a for a, m in zip(lengths[:k-1], marks[:k-1]) if a is not None and m.read >= 0]
    triplet = lengths[k-2:k+1]
    if None in triplet or not incoming:
        return None
    color = e['position']+triplet+[triplet[-1]/max(.1, max(incoming))]
    return dict(color=color, raw=detector['size'])


def augment(r, record):
    marks, start = size.view.frames(r)
    entry = size.simulated(r)
    assert record['seed'] == r['seed']
    assert [p['gate']['stamp'] for p in r['detections']] == [p[0] for p in record['frames']]
    entry['eligible'] = size.usable(entry)
    if 'evidence' not in entry:
        return entry
    # Size correction starts after the first five consecutive side marks.
    held = []
    for d, v in zip(r['detections'], record['frames'], strict=True):
        if len(held) == 5 or d['gate']['read'] >= start:
            break
        if d['face'] and d['ball']:
            assert v[1] == d['ball'][2]
            held.append(v[1])
        else:
            held.clear()
    assert len(held) == 5
    scale = median(held)
    raw = [t[1]/scale if t[1] is not None else None for t in record['frames']]
    trail = [t[2] for t in record['frames']]
    e = entry['evidence']
    extra = add(marks, e, raw, trail)
    end = e['end']+1
    assert add(marks[:end], e, raw[:end], trail[:end]) == extra
    if extra is None:
        del entry['evidence']
    else:
        e.update(extra)
    return entry


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def collect(pins):
    groups, timing, receipts = {}, [], {}
    for name in run.PANELS:
        panel = groups[name] = []
        for i in range(4):
            recorded = ROOT/f'{name}-{i}.json.gz'
            pins[str(recorded)] = run.digest(recorded)
            data = read(recorded)
            for p, digest in data['pins'].items():
                if p not in pins:
                    pins[p] = run.digest(p)
                assert pins[p] == digest, p
            archived = ROOT.parent/f'{size.STREAMS[name]}{i}.json.gz'
            entries = []
            for r, d in zip(read(archived), data['rows'], strict=True):
                timing.extend(t[3]*1.e3 for t in d['frames'] if t[2] is not None)
                if r['level'] is None:
                    continue
                e = augment(r, d)
                e['shutter'] = d['shutter']
                entries.append(e)
            panel.append(entries)
            receipts[recorded.stem] = dict(reads=data['reads'], contacts=data['contacts'],
                frames=sum(len(d['frames']) for d in data['rows']), offers=len(data['rows']))
    return groups, receipts, dict(n=len(timing), mean_ms=mean(timing),
                                  p99_ms=float(np.percentile(timing, 99)))


def forecast(group, w):
    size.replay(group, w)
    for r in group:
        if 'predictions' in r:
            p = r['predictions']
            p['color_wrong'] = 2*p['color']-p['color_update']


def errors(rows):
    ok = [r for r in rows if size.usable(r)]
    return dict(n=len(ok), mae={k: mean(size.error(r, k) for r in ok) for k in ROLES} if ok else {})


def reduce(groups):
    rows = sum(groups, [])
    ok = [r for r in rows if size.usable(r)]
    comparisons = {}
    for k in ('position', 'size', 'raw', 'ballistic'):
        comparisons[k] = size.compare(groups, 'color', k)
    return dict(n=len(rows), eligible=sum(r['eligible'] for r in rows),
                all=errors(ok), first=errors([r for r in ok if not r['n']]),
                later=errors([r for r in ok if r['n']]), comparisons=comparisons,
                shutters={str(s): errors([r for r in ok if r['shutter'] == s])
                          for s in sorted({r['shutter'] for r in rows})})


def signature(e, key):
    # Position columns 7, 9, 11 are low minus 2, low minus left, rise minus low.
    x = e['position']
    lo = x[7]+2.
    return np.array([lo-x[9], lo, lo+x[11], *[10*v for v in e[key][-4:-1]]])


def nearest(recorded, groups):
    sim = [r for r in sum(groups, []) if 'evidence' in r]
    scores = {}
    for mode in ('size', 'raw'):
        links = []
        for d in recorded:
            public = signature(d['evidence'], 'size')
            distance, seed = min((float(np.linalg.norm(signature(r['evidence'], mode)-public)),
                                  r['key']) for r in sim)
            links.append([d['key'], seed, distance])
        scores[mode] = dict(links=links, median=median(p[-1] for p in links),
                            calibration=mean(p[-1] for p in links[:4]),
                            later=mean(p[-1] for p in links[4:]))
    return scores


def report():
    pins = {str(Path(__file__).resolve().relative_to(Path.cwd())): run.digest(__file__)}
    recorded = size.desk(pins)
    groups, verified, timing = collect(pins)
    train = sum(groups.pop('trainA')+groups.pop('trainB'), [])
    w = {k: size.fit(train, k) for k in KEYS}
    source = size.ROOT/'results.json.gz'
    original = read(source)
    pins[str(source)] = run.digest(source)
    assert {r['key'] for r in train}.isdisjoint(
        r['key'] for panel in groups.values() for batch in panel for r in batch)
    if sum(map(size.usable, train)) == original['train']['seen']:
        assert all(w[k] == original['weights'][k] for k in ('position', 'size'))
    stats = {}
    for name, panel in groups.items():
        for g in panel:
            forecast(g, w)
        values = reduce(panel)
        values['nearest'] = nearest(recorded, panel)
        assert values['eligible'] == original['stats'][name]['all']['n']
        stats[name] = values
    return dict(pins=pins, stats=stats, history=groups, receipts=verified, timing=timing,
                training=dict(n=len(train), usable=sum(map(size.usable, train))), weights=w)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    result = report()
    output = ROOT/'results.json.gz'
    if args.record:
        with output.open('xb') as f:
            f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    else:
        assert read(output) == result
    print('CPU', run.cpu(), 'training', result['training'], 'timing', result['timing'])
    print({k: sum(r[k] for r in result['receipts'].values()) for k in ('reads','frames','contacts','offers')})
    print(*ROLES)
    for name, s in result['stats'].items():
        print(name, s['n'], s['eligible'], s['comparisons'])
        for k in ('all', 'first', 'later'):
            print(k, s[k]['n'], *[round(v, 2) for v in s[k]['mae'].values()])
        print('nearest', *(s['nearest'][k]['median'] for k in ('size', 'raw')))


if __name__ == '__main__':
    main()
