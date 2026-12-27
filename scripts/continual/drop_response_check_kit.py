"""CL1778. Check the local file reader on public simulation exports and package it."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import drop_response_check_ready as reader, drop_response_check_score as study

ROOT = study.ROOT
READY = '60995ea553a0cc5699c8737509513c77641f5f0b805aa0b4f20be6798ed56399'
VIEWS = (0, -60, 60, -150, 150)
PACKAGE = ROOT/'drop-response.zip'
HISTORIES = {**{k:(p+'-{}.json.gz', 4) for k, p in study.PANELS.items()},
             '1514-uniform':('cl1514_setup_lesson/active-{}-uniform.json.gz', 4),
             '1514-locked':('cl1514_setup_lesson/active-{}-locked.json.gz', 4),
             '1737':('cl1737_timing_transfer/prior-{}.json.gz', 4),
             '1774':('cl1774_landing_play/active-{}.json.gz', 28)}


def convert(row):
    active = next((t['obs']['now'] for t in row['trace'] if t['started']), None)
    if active is None:
        return None
    detections = row['detections']
    held = [f['face'] for f in detections if f['face'] and f['gate']['read'] < 0][:5]
    survey = list(map(median, zip(*held)))
    data = dict(version=3, active=100.+active, survey=dict(blade=survey), summary=dict(demo=False),
                samples=[], marks=[])
    for f in detections:
        g = f['gate']
        data['samples'].append(dict(stamp=100.+g['stamp'], sampled=100.+g['read']))
        data['marks'].append([f['face'] and f['face'][:2], f['ball'], None])
    return data


def shift(data, drift, radius):
    view = deepcopy(data)
    for m, s in zip(view['marks'], view['samples'], strict=True):
        if drift is None and s['sampled'] > view['active']:
            m[1] = None
        elif drift:
            delta = drift * max(0., s['stamp']-view['active']) * radius / 20.
            for mark in m[:2]:
                if mark:
                    mark[1] -= delta
    return view


def evaluate(row):
    data = convert(row)
    views = {}
    if data:
        base = reader.inspect(data)
        for drift in VIEWS:
            # A missing scale gives no estimate. Keep this case unscored on every view.
            if not drift or not base['scale_px']:
                views[drift] = base
            else:
                views[drift] = reader.inspect(shift(data, drift, base['scale_px']))
    return dict(id=row['seed'], held=row['level'] is None, views=views, actual=study.grade(row)), data


def summarize(rows, drift, mode):
    actual = correct = wrong = large = robust = bad = included = hits = absent = 0
    status = Counter()
    for r in rows:
        if r['held']:
            continue
        t = r['actual']
        actual += int(bool(t))
        large += int(bool(t and t['large']))
        view = r['views'].get(drift, {})
        p = view.get(mode, {})
        status[p.get('status', view.get('status', 'inactive'))] += 1
        if p.get('status') != 'estimated':
            continue
        if t:
            hits += 1
            lo, hi = p['launch_mm_s']
            included += int(lo <= t['speed']*1000 <= hi)
        else:
            absent += 1
        if t and t['large']:
            correct += int(p['above_50'])
            robust += int(p['above_50_allow_drift'])
        else:
            wrong += int(p['above_50'])
            bad += int(p['above_50_allow_drift'])
    return dict(releases=sum(status.values()), held=sum(r['held'] for r in rows),
                held_active=sum(bool(r['views']) and r['held'] for r in rows),
                actual=actual, actual_large=large, status=status, correct=correct, wrong=wrong,
                robust_correct=robust, robust_wrong=bad, estimated=hits, included=included,
                no_contact=absent)


def compute():
    pins = {}
    files = (ROOT/'READY.md', ROOT/'results.json.gz', Path(__file__),
             Path(study.__file__), Path(reader.__file__), Path(reader.eye.__file__),
             Path(reader.fields.__file__))
    for path in files:
        study.source(path, pins)
    if pins[str(ROOT/'READY.md')] != READY:
        raise ValueError('Protocol mismatch')
    for name in ('practice', 'desk', 'attempt', 'ready'):
        key = study.DESK.split(':')[0] + f':scripts/bouncing/{name}.py'
        pins[key] = sha256(subprocess.check_output(['git', 'show', key])).hexdigest()
    inputs = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))['pins']
    if any(pins[k] != inputs[k] for k in pins.keys() & inputs.keys()):
        raise ValueError('Main screen code changed')
    panels, examples = {}, {}
    for key, (template, count) in HISTORIES.items():
        rows = panels[key] = []
        for group in range(count):
            filename = template.format(group)
            if key == "1774" and group >= 24:
                filename = filename.replace("active-", "select-")
            path = ROOT.parent / filename
            blob = study.source(path, pins)
            for row in json.loads(gzip.decompress(blob)):
                record, data = evaluate(row)
                rows.append(record)
                if data and record['views'][0].get('primary', {}).get('above_50'):
                    examples.setdefault('simulated', data)
    examples['missing'] = shift(examples['simulated'], None, None)
    stats = {k:{mode:{d:summarize(rows, d, mode) for d in VIEWS} for mode in ('primary', 'wide')}
             for k, rows in panels.items()}
    return dict(pins=pins, rows=panels, stats=stats), examples


def zip_bytes(files):
    target = BytesIO()
    with ZipFile(target, 'w') as archive:
        for name, blob in files.items():
            archive.writestr(ZipInfo(name), blob, compress_type=ZIP_DEFLATED)
    return target.getvalue()


def package(examples):
    modules = [Path(m.__file__) for m in (reader, reader.eye, reader.fields)]
    app = zip_bytes({'__main__.py':'from review.drop_response_check_ready import main\nraise SystemExit(main())\n',
                     'review/__init__.py':'', **{'review/'+p.name:p.read_bytes() for p in modules}})
    kit = zip_bytes({'review.pyz':app, 'START.md':(ROOT/'START.md').read_bytes(),
                     **{k+'.json':json.dumps(v, allow_nan=False) for k, v in examples.items()}})
    with TemporaryDirectory() as tmp:
        with ZipFile(BytesIO(kit)) as archive:
            archive.extractall(tmp)
        for name, data in examples.items():
            cmd = [sys.executable, '-I', '-B', 'review.pyz', name+'.json']
            report = json.loads(subprocess.check_output([*cmd, '--json'], cwd=tmp))
            if report != reader.packet([reader.inspect(data)]):
                raise ValueError('Isolated reader differs')
            print(subprocess.check_output(cmd, cwd=tmp).decode())
    return kit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    result, examples = compute()
    kit = package(examples)
    result['package'] = sha256(kit).hexdigest()
    data = json.dumps(result, allow_nan=False, separators=(',', ':')).encode()
    path = ROOT/'kit.json.gz'
    if args.record:
        with path.open('xb') as out:
            out.write(gzip.compress(data, mtime=0))
        with PACKAGE.open('xb') as out:
            out.write(kit)
    elif gzip.decompress(path.read_bytes()) != data or PACKAGE.read_bytes() != kit:
        raise ValueError('Reader replay differs')
    for k, stats in result['stats'].items():
        print(k, stats['primary'][0])


if __name__ == '__main__':
    main()
