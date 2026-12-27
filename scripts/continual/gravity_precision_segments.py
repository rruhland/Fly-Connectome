"""CL1729. Which segment needs the absolute center?"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import atan, degrees
from pathlib import Path
from statistics import mean
import subprocess

from .gravity_precision_score import ROOT, OUT, prior, fit

SAVE = ROOT/'segments.json'


def delete_one(rows):
    points = fit.segments(rows, False)['down']
    first = fit.measure(points, rows, [])['stamped']
    angles = [fit.measure(points[:i]+points[i+1:], rows, []).get('stamped') for i in range(len(points))]
    delta = [abs(a-first) for a in angles if a is not None]
    return dict(original=first, deleted=angles, supported=len(delta),
                largest=max(delta, default=None), over=sum(z>1. for z in delta))


def separate(row, label):
    target = row['leveling']['raw']['angle']-row['leveling']['angle']-label
    records = {}
    frames = row['detections']
    for key, (marks, radius) in zip(('descent', 'rebound'), fit.resting_pitch.flights(frames)):
        shifted = []
        for i, stamp, x, y, r, face in marks:
            u, v, _ = frames[i]['face']
            shifted.append((i, stamp, x-u, y-v, r, 0.))
        estimates = []
        for segment in (marks, shifted):
            terms = fit.resting_pitch.component(segment, radius, False)
            estimates.append(None if not terms else -degrees(atan(terms[0]/terms[1])))
        records[key] = estimates
    return dict(seed=row['seed'], data=records, target=target)


def run():
    base = json.loads(gzip.decompress(OUT.read_bytes()))
    pins = base['pins']
    for path, digest in pins.items():
        if ':' not in path:
            assert sha256(Path(path).read_bytes()).hexdigest() == digest
    path = fit.desk_impulse.DESK+'optical.csv'
    data = subprocess.check_output(['git', 'show', path])
    assert sha256(data).hexdigest() == pins[path]
    rows = list(csv.DictReader(data.decode().splitlines()))
    stress = {str(i):delete_one([r for r in rows if int(r['id'])==i]) for i in range(51,59)}
    sim = []
    targets = json.loads(gzip.decompress(prior.OUT.read_bytes()))['rows']
    values = {r['seed']:r['actual'] for r in targets}
    for folder in prior.TEST.values():
        for g in range(4):
            file = ROOT.parent/f'{folder}-{g}.json.gz'
            for row in json.loads(gzip.decompress(file.read_bytes()))[:-1]:
                sim.append(separate(row, values[row['seed']]))
    stats = {}
    for key in ('descent', 'rebound'):
        usable = [r for r in sim if key in r['data'] and None not in r['data'][key]]
        stats[key] = dict(shared=len(usable), mae=[mean(abs(r['data'][key][i]-r['target'])
                          for r in usable) for i in range(2)])
    inputs = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
              for p in (Path(__file__), OUT, ROOT/'SEGMENTS.md')}
    return dict(stress=stress, sim=sim, stats=stats, pins=inputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    data = run()
    blob = json.dumps(data, sort_keys=True, allow_nan=False)+'\n'
    if parser.parse_args().record:
        with SAVE.open('x') as f:
            f.write(blob)
    elif SAVE.read_text() != blob:
        raise ValueError("Archive differs")
    print(data['stats'])
    for k, v in data['stress'].items():
        print(k, v['supported'], v['over'], v['largest'])


if __name__ == '__main__':
    main()
