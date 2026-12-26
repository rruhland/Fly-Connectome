"""CL1586. Paired camera and actuator history reader, independent of simulation."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

from . import desk_energy, moving_low as model, rise_size as size

ROOT = Path('artifacts/cl1586_moving_low')
PREDICT = ('full', 'static', 'reverse', 'equal', 'stamped', 'position')
ROLES = PREDICT+tuple(k+'_update' for k in PREDICT)+('wrong', 'cold', 'fixed', 'ballistic')


def extract(row, marks, readings):
    out = dict(key=row['key'], eligible=size.usable(row))
    if 'target' in row:
        out['target'] = row['target']
    if 'evidence' not in row:
        return out
    e = row['evidence']
    prefix = marks[:e['end']+1]
    assert e['at'] == prefix[-1].read
    predicted = model.infer(prefix, readings)
    if predicted is None:
        return out
    # The command on the deciding exchange is not yet available.
    cut = [(t, x, u if t < e['at']-1.e-7 else None)
           for t, x, u in readings if t <= e['at']+1.e-7]
    assert model.infer(prefix, cut) == predicted
    stamped = model.infer(prefix, cut, stamped=True)
    out.update(evidence=dict(**predicted, stamped=stamped['full'],
                             position=row['predictions']['position'], ballistic=e['ballistic']),
               lead=row.get('lead'), base=e['first']-model.LAG-e['at'])
    return out


def measured(rows, pins):
    source = size.view.lens.DESK.replace('optical.csv', 'readings.csv')
    raw = subprocess.check_output(['git', 'show', source])
    pins[source] = sha256(raw).hexdigest()
    frames = size.view.real(pins)
    records = {k: [] for k in frames}
    for d in csv.DictReader(raw.decode().splitlines()):
        i = int(d['id'])
        if i in records:
            q, u = [np.array([float(d[f'{k}_{joint}_deg']) for joint in ('shoulder','elbow','wrist')])
                    for k in ('enc', 'cmd')]
            records[i].append((float(d['read_ms']), float(q@desk_energy.LEVER),
                               float(u@desk_energy.LEVER)))
    return [extract(r, frames[r['key']], records[r['key']]) for r in rows]


def simulation(rows, name, g, pins):
    path = ROOT.parent/f'{size.STREAMS[name]}{g}.json.gz'
    pins[str(path)] = size.view.cpu.digest(path)
    archive = [r for r in read(path) if r['level'] is not None]
    out = []
    for a, r in zip(archive, rows, strict=True):
        assert a['seed'] == r['key']
        marks, start = size.view.frames(a)
        readings = []
        if start is not None:
            q = [t for t in a['trace'] if t['obs']['now'] >= start-1.e-8]
            origin = np.array(a['prefix']['origin'][1:4])
            for t in q:
                lifted = np.subtract(t['encoder'], q[0]['encoder'])
                target = t['issued'][1:4]-origin
                readings.append((1000*(t['obs']['now']-start), float(lifted@desk_energy.LEVER),
                                 float(target@desk_energy.LEVER)))
        out.append(extract(r, marks, readings))
    return out


def replay(rows):
    bias = dict.fromkeys(PREDICT, 0.)
    n, total = 0, 250.
    for r in rows:
        if 'evidence' not in r:
            continue
        e = r['evidence']
        p = {k: e[k] for k in PREDICT}
        p.update({k+'_update': e[k]+bias[k]/(n+1) for k in PREDICT})
        p.update(wrong=e['full']-bias['full']/(n+1), ballistic=e['ballistic'],
                 cold=total/(1+n), fixed=250.)
        r.update(n=n, predictions=p)
        if 'target' in r:
            n += 1
            total += r['target']
            for k in PREDICT:
                bias[k] += r['target']-e[k]


def errors(rows):
    return dict(n=len(rows), mae={k: mean(size.error(r, k) for r in rows) for k in ROLES}
                if rows else {})


def grade(groups, desk):
    rows = sum(groups, [])
    ok = [r for r in rows if size.usable(r)]
    blocks = [[r] for r in rows] if desk else groups
    lead = [('40' if desk else 'sim', r) for r in ok if r.get('lead')]
    contrasts = {k: size.compare(blocks, 'full', k)
                 for k in ('static', 'reverse', 'equal', 'position', 'ballistic')}
    active = {}
    if not desk:
        # Include all available simulations with a contact even if the camera
        # never confirmed its second low. These outcomes are never training labels.
        actual = [r for r in rows if r.get('lead')]
        active = dict(n=len(actual), mae={k: mean(abs(r['lead']['sim']-r['base']-r['predictions'][k])
                                               for r in actual) for k in ROLES} if actual else {})
    return dict(n=len(rows), eligible=sum(r['eligible'] for r in rows),
                first=errors([r for r in ok if not r['n']]), later=errors([r for r in ok if r['n']]),
                all=errors(ok), lead=dict(n=len(lead), by100=sum(r['lead'][k]>=100.-1.e-7 for k,r in lead)),
                contrasts=contrasts, physical=active)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def report():
    source = size.ROOT/'results.json.gz'
    files = [source, ROOT/'PROTOCOL.md', Path(__file__), Path(model.__file__), Path(size.__file__),
             Path(desk_energy.__file__), Path(size.view.__file__), Path(size.view.lens.__file__),
             Path(size.view.cpu.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): size.view.cpu.digest(p) for p in files}
    baseline = read(source)
    data, stats = {}, {}
    for name, groups in baseline['rows'].items():
        panel = data[name] = []
        for i, rows in enumerate(groups):
            batch = measured(rows, pins) if name == 'desk' else simulation(rows, name, i, pins)
            replay(batch)
            panel.append(batch)
        stats[name] = grade(panel, name == 'desk')
    for key, digest in baseline['pins'].items():
        if key in pins:
            assert pins[key] == digest
    return dict(pins=pins, stats=stats, rows=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    result = report()
    path = ROOT/'results.json.gz'
    if args.record:
        with path.open('xb') as f:
            f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    else:
        assert read(path) == result
    print('CPU', size.view.cpu.cpu(), *ROLES)
    for name, s in result['stats'].items():
        print(name, s['n'], s['eligible'], s['lead'], s['contrasts']['position'])
        for phase in ('first', 'later', 'all', 'physical'):
            if s[phase]:
                print(phase, s[phase]['n'], *[round(v, 2) for v in s[phase]['mae'].values()])


if __name__ == '__main__':
    main()
