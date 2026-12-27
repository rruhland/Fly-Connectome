"""CL1733. Audit the public logger and check projected observations on saved simulations."""
import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import preparation_arc, ready_optical_check as tool, resting_pitch


ROOT = Path('artifacts/cl1733_ready_optical_check')
SOURCE = ROOT.parent/'cl1726_adaptive_level'
GIT = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91'
LOGGER = ('bouncing/ready.py','bouncing/ready_views.py','bouncing/attempt.py','bouncing/desk.py',
          'bouncing/practice.py','continual/bounce_scene.py','continual/bounce_desk.py',
          'bouncing/plumb_audit.py','continual/bounce_plumb.py','continual/bounce_chord.py')
OUT = ROOT/'results.json.gz'
PACKAGE = ROOT/'ready-optical-check.zip'


def registered(lev):
    """Map one measured stationary shape to the simulated detector's rotated image."""
    return rotate_shape(lev["raw"]["shape"], -lev["angle"])


def rotate_shape(matrix, degrees):
    theta = radians(-degrees)
    r = ((cos(theta), sin(theta)), (-sin(theta), cos(theta)))
    return [[sum(r[i][a]*matrix[a][b]*r[j][b] for a in range(2) for b in range(2))
             for j in range(2)] for i in range(2)]


def convert(row):
    """Numeric measurement subset only. No simulator labels."""
    start = next((t['obs']['now'] for t in row['trace'] if t['started']), None)
    d = row['detections']
    held = [m['face'] for m in d if m['face'] and m['gate']['read'] < 0][:5]
    ref = list(map(median, zip(*held)))
    data = dict(version=3, summary=dict(demo=False), active=None if start is None else 100.+start,
                survey=dict(blade=ref), samples=[], marks=[], onset=dict(wrist=[]),
                table_outlines=[])
    matrix = registered(row['leveling'])
    for m in d:
        t, read = m['gate']['stamp']+100., m['gate']['read']+100.
        w = m.get('wrist')
        face = m['face'] and m['face'][:2]
        hand = w and w['ball']
        data['marks'].append([face, m['ball'], hand])
        data['samples'].append(dict(stamp=t, sampled=read))
        data['onset']['wrist'].append([w['stamp']+100.]*2 if hand else None)
        # The simulation supplies one pre-rotation ellipse, not a sequence.
        # Repeat it only to test the registered-coordinate calculation.
        if face and read <= 100.:
            data['table_outlines'].append([t, matrix])
    return data


def rotate(data, degrees):
    s, c = sin(radians(degrees)), cos(radians(degrees))
    rotated = deepcopy(data)
    x, y, _ = data['survey']['blade']
    for marks in rotated['marks']:
        for point in marks[:2]:
            if point:
                u, v = point[0]-x, point[1]-y
                point[:2] = x+c*u-s*v, y+s*u+c*v
    rotated['table_outlines'] = [[stamp, rotate_shape(shape, degrees)]
                                 for stamp, shape in data['table_outlines']]
    return rotated


def compare(row):
    data = convert(row)
    truth = resting_pitch.gravity(row['detections'])
    drift = preparation_arc.from_trace(row)[0]
    if data['active'] is None:
        try:
            tool.inspect(data)
        except ValueError as e:
            assert str(e)=='No recorded activation'
            return dict(seed=row['seed'], active=False)
        raise AssertionError("Inactive record accepted")
    report = tool.inspect(data)
    minimal = deepcopy(data)
    del minimal['table_outlines']
    check = tool.inspect(minimal)
    assert check['blade_minus_gravity_deg'] is None
    assert all(report[k] == check[k] for k in ('drift_mm_s','gravity_deg'))
    target = dict(gravity_deg=truth, drift_mm_s=None if drift is None else 1000*drift,
                  blade_minus_gravity_deg=None if truth is None else
                  row['leveling']['raw']['angle']-row['leveling']['angle']-truth)
    transformed = {str(angle):tool.inspect(rotate(data,angle)) for angle in (-10, 10)}
    return dict(seed=row['seed'], active=True, measured=report, target=target, rotated=transformed)


def stats(rows):
    active = [r for r in rows if r['active']]
    def summary(k):
        shared = [r for r in active if r['measured'][k] is not None and r['target'][k] is not None]
        errors = [abs(r['measured'][k]-r['target'][k]) for r in shared]
        mismatch = [r['seed'] for r in active if (r['measured'][k] is None)!=(r['target'][k] is None)]
        return dict(shared=len(errors), missing=len(active)-len(errors), mismatch=mismatch,
                    worst=max(errors,default=None), different=[r['seed'] for r, e in
                    zip(shared, errors, strict=True) if e > (1.e-5 if k=='drift_mm_s' else 1.e-6)])
    return dict(drops=len(active), holds=len(rows)-len(active), **{k:summary(k) for k in tool.VALUES})


def alignment(rows):
    active = [r for r in rows if r['active']]
    out = {}
    for angle in (-10, 10):
        result = {}
        for key in tool.VALUES:
            pairs = [(r['measured'][key], r['rotated'][str(angle)][key]) for r in active]
            matched = [(x+(angle if key=='gravity_deg' else 0.),y)
                       for x,y in pairs if x is not None and y is not None]
            err = [abs(x-y) for x,y in matched]
            result[key] = dict(n=len(err), median=median(err), worst=max(err),
                               reversed=sum(x*y < 0 for x,y in matched))
        out[str(angle)] = result
    return out


def run():
    files = [Path(__file__), ROOT/'PROTOCOL.md', ROOT/'ROTATION.md', Path(tool.__file__),
             Path(preparation_arc.__file__), Path(resting_pitch.__file__)]
    pins = {}
    for name in LOGGER:
        source = f'{GIT}:scripts/{name}'
        pins[source] = sha256(subprocess.check_output(['git','show',source])).hexdigest()
    rows = []
    for actor in ('prior','adapt','reverse'):
        for group in range(4):
            path = SOURCE/f'{actor}-{group}.json.gz'
            files.append(path)
            archive = json.loads(gzip.decompress(path.read_bytes()))
            rows.extend(dict(actor=actor, group=group, **compare(row)) for row in archive)
    older = []
    for i in range(2):
        path = ROOT.parent/f'cl1300_ready_feedback/example/drop-{i}.json'
        files.append(path)
        older.append(tool.inspect(json.loads(path.read_bytes())))
    assert len(rows)==84
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                 for p in files})
    return dict(stats=stats(rows), rotation=alignment(rows), rows=rows, older=older, pins=pins)


def bundle(create):
    source = Path(tool.__file__)
    example = convert(json.loads(gzip.decompress((SOURCE/'prior-0.json.gz').read_bytes()))[0])
    contents = {source.name:source.read_bytes(), 'START.md':(ROOT/'START.md').read_bytes(),
                'example.json':(json.dumps(example, allow_nan=False, separators=(',',':'))+'\n').encode()}
    if create:
        with ZipFile(PACKAGE, 'x') as archive:
            for name, blob in contents.items():
                info = ZipInfo(name)
                info.external_attr = 0o100644 << 16
                archive.writestr(info, blob, compress_type=ZIP_DEFLATED)
    with ZipFile(PACKAGE) as archive, tempfile.TemporaryDirectory() as tmp:
        assert archive.namelist()==list(contents)
        for name, blob in contents.items():
            assert archive.read(name)==blob
            (Path(tmp)/name).write_bytes(blob)
        result = subprocess.check_output([sys.executable, '-I', '-B', source.name, 'example.json',
                                          '--json'], cwd=tmp)
        parsed = json.loads(result)
        assert parsed['drops']==[tool.inspect(example)]
        print(parsed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record', action='store_true')
    p.add_argument('--bundle', action='store_true')
    args = p.parse_args()
    if args.bundle:
        bundle(args.record)
        return
    result = run()
    blob = json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    print(result['stats'], result['rotation'])
    if args.record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob, mtime=0))
    elif gzip.decompress(OUT.read_bytes()) != blob:
        raise ValueError("Results differ")


if __name__ == '__main__':
    main()
