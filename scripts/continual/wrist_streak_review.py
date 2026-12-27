"""CL1788. Verify and package the offline clock reader using synthetic numeric records."""
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import wrist_streak_clock as clock, wrist_streak_score as study

ROOT = study.ROOT
images = study.images


def project(r, samples, name):
    """Use the numeric subset logged in the CL1733 comparison."""
    active = next((t['obs']['now'] for t in r['trace'] if t['started']), None)
    clip = study.clip(r)
    faces = [m['face'] for m in clip if m['face'] and m['gate']['read'] < 0][:5]
    survey = list(map(median, zip(*faces)))
    data = dict(version=3, summary=dict(demo=False), survey=dict(blade=survey),
                active=None if active is None else 100.+active,
                samples=[], marks=[], onset=dict(wrist=[]))
    for d in clip:
        w = d['wrist']
        hand = w and samples[w['stamp']][name]['ball']
        watch = [100.+w['stamp']]*2 if hand else None
        data['samples'].append(dict(stamp=100.+d['gate']['stamp'], sampled=100.+d['gate']['read']))
        data['marks'].append([d['face'] and d['face'][:2], d['ball'], hand])
        data['onset']['wrist'].append(watch)
    return data


def verify(name, events, report, prefix, active):
    rows = []
    for j, (f, e) in enumerate(zip(prefix[-3:], events, strict=True), len(prefix)-3):
        assert (e['at'], e['read']) == (f.stamp, f.read)
        found = [gap for gap in report['gaps'] if gap['index'] == j]
        if f.visible or f.read < active:
            assert not found
            continue
        gap, = found
        earlier = prefix[:j]
        anchor = max((p.stamp for p in earlier if p.read < f.read and p.visible), default=None)
        assert e['anchor'] == anchor
        prior = [p.wrist for p in earlier if p.mark]
        if f.mark and f.wrist not in prior and anchor is not None:
            assert isclose(gap['lead_ms'], 1000*(f.wrist-anchor), abs_tol=1.e-8)
        else:
            assert gap['lead_ms'] is None
        rows.append(dict(seed=e['seed'], name=name, slot=e['slot'], omitted=e['omitted'],
                         true_lead_ms=e['true_lead_ms'], **gap))
    return rows


def summary(rows):
    common = [r for r in rows if r['lead_ms'] is not None]
    measures = {}
    for key in ('lead_ms', 'minus16_ms', 'minus32_ms'):
        measures[key] = dict(positive=sum(r[key] > 0 for r in common),
                             false_positive=sum(r[key] > 0 >= r['true_lead_ms'] for r in common),
                             false_negative=sum(r[key] <= 0 < r['true_lead_ms'] for r in common))
    return dict(n=len(rows), distinct=len(common), later=sum(r['true_lead_ms'] > 0 for r in common),
                stale=[r['seed'] for r in common if r['true_lead_ms'] <= 0], **measures)


def compute():
    root = ROOT/'results.json.gz'
    files = [root, ROOT/'OFFLINE.md', Path(clock.__file__), Path(clock.reader.__file__), Path(__file__)]
    events = images.load(root)['events']
    summaries, table, example = {}, [], None
    for i in range(28):
        r, samples = study.read(i, files)
        for name in ('original', 'late'):
            data = project(r, samples, name)
            if i >= 24:
                try:
                    clock.timing(data)
                except ValueError as exc:
                    assert str(exc) == 'No recorded activation'
                    continue
                raise AssertionError('Unlaunched record accepted')
            report = clock.timing(data)
            source = [e for e in events if e['name'] == name and e['index'] == i]
            table.extend(verify(name, source, report, study.public(r, samples, name == 'late'),
                                data['active']-100.))
            if i == 4 and name == 'original':
                example = data
    for name in ('original', 'late'):
        summaries[name] = summary([r for r in table if r['name'] == name])
    return dict(rows=table, summary=summaries, pins=images.pin(files)), example


def bundle(files):
    out = BytesIO()
    with ZipFile(out,'w') as z:
        for name, value in files.items():
            z.writestr(ZipInfo(name, (2026,12,27,0,0,0)), value, compress_type=ZIP_DEFLATED)
    return out.getvalue()


def package(example):
    app = bundle({'__main__.py': Path(clock.__file__).read_bytes(),
                  'ready_optical_check.py': Path(clock.reader.__file__).read_bytes()})
    return bundle({'review.pyz': app, 'simulated.json': json.dumps(example, allow_nan=False)+'\n',
                   'START.md': (ROOT/'START.md').read_bytes()})


if __name__ == '__main__':
    data, simulated = compute()
    images.archive(ROOT/'clock.json.gz', data)
    print(data['summary'])
    zipped = package(simulated)
    path = ROOT/'wrist-clock.zip'
    if path.exists():
        assert path.read_bytes() == zipped
    else:
        with path.open('xb') as stream:
            stream.write(zipped)
    print('CPU seconds', images.cpu())
