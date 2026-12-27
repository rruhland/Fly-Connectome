"""CL1788. Chronological public prediction and separate timing and impostor grades."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean, median

from . import wrist_streak as obs
from . import wrist_streak_images as images

ROOT = images.ROOT
TRAIN = Path('artifacts/cl1774_landing_play')
MODES = ('velocity', 'gravity', 'fixed', 'carry', 'optics', 'reset', 'cold', 'between')
CASES = ('original', 'stationary', 'empty', *images.SHIFTS)


def clip(r):
    """The available clip ends with the third examination opportunity."""
    events = r['detections']
    end = next(j for j, d in enumerate(events) if d['gate']['stamp'] >= .200) + 3
    assert end <= len(events)
    return events[:end]


def public(r, samples=None, delayed=False):
    """Strip the simulator channels. Only original wrist pairings are eligible."""
    inputs = []
    reads = {t['obs']['now']: t for t in r['trace']}
    for d in clip(r):
        stamp, now = d['gate']['stamp'], d['gate']['read']
        trace, w = reads[now], d['wrist']
        wrist = mark = None
        if w:
            assert w in trace['obs']['hand']
            wrist, mark = w['stamp'], w['ball']
            if samples is not None:
                assert samples[wrist]['original']['ball'] == mark
                if delayed:
                    mark = samples[wrist]['late']['ball']
        inputs.append(obs.Frame(stamp, now, d['ball'] is not None, wrist,
                                tuple(mark) if mark else None, tuple(trace['encoder'])))
    return inputs


def practice(files):
    models = dict(carry=obs.Memory(), optics=obs.Memory(arm=False))
    for i in range(24):
        p = TRAIN/f'prior-{i}.json.gz'
        files.append(p)
        r, = images.load(p)
        assert r['seed'] == 177401+i
        obs.observe(public(r), models)
    assert models['carry'].lessons == models['optics'].lessons
    return models


def audit(view):
    """Check exact manifests for the original scenes and passive acquisition."""
    assert images.pin(list(map(Path, view['pins']))) == view['pins']
    for p in view['pins']:
        if Path(p).name.startswith('cost-'):
            pins = json.loads(Path(p).read_bytes())['pins']
            assert images.pin(list(map(Path, pins))) == pins


def read(i, files):
    role = images.role(i)
    p = ROOT/f'view-{i}.json.gz'
    files.append(p)
    view = images.load(p)
    audit(view)
    samples = {v['stamp']: v for v in view['stream']}
    assert len(samples) == len(view['stream'])
    r, = images.load(images.SOURCE/f'{role}-{i}.json.gz')
    assert r['seed'] == view['seed'] == 178401+i
    return r, samples


def grade(i, predictions, samples):
    """Open masks and exposure times only after predictions have been made."""
    cost = json.loads((images.SOURCE/f'cost-{images.role(i)}-{i}.json').read_bytes())
    side_time = {t: (low+high)/2 for t, _, low, high in cost['receipts'][0]}
    masks, = cost['log']
    assert len(masks) == 3
    output = []
    for name, rows in predictions.items():
        late = name == 'late'
        for j, (row, mask) in enumerate(zip(rows[-3:], masks, strict=True)):
            assert (row['read'], row['at']) == (mask['read'], mask['stamp'])
            sample = samples.get(row['wrist'])
            alternatives = dict(original=sample[name]) if sample else {}
            if not late and sample:
                alternatives.update(sample['cases'])
                assert set(CASES) == alternatives.keys()
            exams = {}
            for k in (('original',) if late else CASES):
                x = alternatives.get(k, {})
                exams[k] = obs.check(row, x.get('ball'), x.get('extent'))
            lead = None
            if sample and row['anchor'] is not None:
                midpoint = median(sample['exposure']) - (.016 if late else 0.)
                lead = 1000 * (midpoint - side_time[row['anchor']])
            output.append(dict(index=i, slot=j, name=name, seed=178401+i, omitted=mask['remove'],
                               natural=mask['mark'] is None, true_lead_ms=lead, exams=exams, **row))
    return output


def yes(exam, mode, both=False):
    if mode in ('measured', 'descent', 'streak'):
        return exam[mode]
    return mode in exam['both' if both else 'center']


def matched(rows, key, mode, both):
    return [r['seed'] for r in rows if yes(r['exams'][key], mode, both)]


def summary(rows, cases):
    n = len(rows)
    raw = [r['exams']['original'] for r in rows]
    assert all(not x['error'] or set(x['error']) == set(MODES) for x in raw)
    common = [x for x in raw if x['error']]
    error = {m: fmean(x['error'][m] for x in common) for m in MODES} if common else {}
    results = {}
    for m in ('measured', 'descent', 'streak', *MODES):
        for both in ((False, True) if m in MODES else (False,)):
            name = m + ('_streak' if both else '')
            results[name] = {k: sum(yes(r['exams'][k], m, both) for r in rows) for k in cases}
    ready = [r for r in rows if r['state'] == 'ready' and r['true_lead_ms'] is not None]
    return dict(n=n, counts=results, state=dict(Counter(r['state'] for r in rows)),
                comparable=len(common), error=error,
                min_lead_ms=min((r['true_lead_ms'] for r in ready), default=None),
                stale=[r['seed'] for r in ready if r['true_lead_ms'] <= 0],
                stale_matched=[r['seed'] for r in ready if r['true_lead_ms'] <= 0 and
                               yes(r['exams']['original'], 'carry', True)])


def summarize(events):
    report = {}
    for name in ('original', 'late'):
        cases = CASES if name == 'original' else ('original',)
        rows = [x for x in events if x['name'] == name]
        held = [x for x in rows if x['index'] >= 24]
        releases = [x for x in rows if x['index'] < 24]
        primary = [x for x in releases if x['slot'] == 0]
        assert len(primary) == 24
        groups = dict(primary=primary, holds=held,
                      costly=[x for x in primary if x['index'] in range(4,8)],
                      interrupted=[x for x in primary if x['omitted']],
                      natural=[x for x in releases if x['natural']],
                      following=[x for x in releases if x['slot'] == 1],
                      third=[x for x in releases if x['slot'] == 2],
                      first=[x for x in primary if x['index']%4 == 0],
                      later=[x for x in primary if x['index']%4 > 0])
        for g in range(6):
            groups[f'group{g}'] = [x for x in primary if x['index']//4 == g]
            groups[f'omit{g}'] = [x for x in primary if x['index']//4 != g]
        stats = {k: summary(v, cases) for k, v in groups.items()}
        changes = {}
        for both in (True, False):
            keep = set(matched(primary, 'original', 'carry', both))
            for m in MODES:
                control = set(matched(primary, 'original', m, both))
                changes[m + ('_streak' if both else '')] = dict(gain=sorted(keep-control),
                                                                lose=sorted(control-keep))
        report[name] = dict(groups=stats, changes=changes)
    return report


def compute():
    files = [Path(__file__), Path(obs.__file__), ROOT/'PROTOCOL.md', ROOT/'CLOCK.md']
    models = practice(files)
    events = []
    for i in range(28):
        if i % 4 == 0 or i >= 24:
            sessions = {n: obs.Session(models) for n in ('original', 'late')}
        r, samples = read(i, files)
        predictions = {k: s.offer(public(r, samples, k == 'late')) for k,s in sessions.items()}
        events.extend(grade(i, predictions, samples))
    return dict(summary=summarize(events), events=events, pins=images.pin(files),
                practice=models['carry'].lessons)


if __name__ == '__main__':
    data = compute()
    images.archive(ROOT/'results.json.gz', data)
    for k, v in data['summary'].items():
        print(k, v['groups']['primary'])
    print('CPU seconds', images.cpu())
