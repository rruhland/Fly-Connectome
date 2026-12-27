"""CL1647. Blind development replay, followed by grading from removed centers."""
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import reversal_evidence as observer

ROOT = Path('artifacts/cl1647_reversal_evidence')
LOCK = 'a2f742ea45627ea19d907635b802dbb08658813e618fd3c910c02953874d5ac9'
AUDIT = '0787b1b289e3fd0b92bbbc095da4ce268ab72703e576af2237ad132979c72b16'
TRAIN = 'cl1530_stopping_play/uniform-instant'
PANELS = dict(native='cl1642_flicker_play/cap', free='cl1410_free_drop/vision/local/part',
              recoil='cl1555_flight_switch/both-zero', wait='cl1637_waiting_flight/warm')


def path(source, group):
    return Path('artifacts') / f'{source}-{group}.json.gz'


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def views(record):
    """Drop all derived fields, including velocities and permission state."""
    hand = {r['obs']['now']: r['obs']['hand'] for r in record['trace']}
    out = []
    for d in record['detections'][:36]:
        gate = d['gate']
        if d['wrist'] and d['wrist'] not in hand[gate['read']]:
            raise ValueError('Wrist mark absent at read')
        out.append(observer.Frame(gate['stamp'], gate['read'], d['ball'], d['face'], d['wrist']))
    return out


def mask(frames, pattern):
    start = next(i for i, f in enumerate(frames) if f.stamp >= .200)
    hidden = [start + k for k in ((0,), (0, 2), (0, 1, 2))[pattern]]
    assert min(hidden) >= 12 and max(hidden) < len(frames)
    blind = [replace(f, ball=None) if i in hidden else f for i, f in enumerate(frames)]
    return blind, hidden


def session(records, prior, group, native):
    recent = ()
    outputs = []
    for r in records:
        frames = views(r)
        if not native:
            frames, _ = mask(frames, (r['offer'] + group) % 3)
        predictions, lessons = observer.observe(frames, prior, recent)
        outputs.append(dict(seed=r['seed'], offer=r['offer'], practice=sum(map(len, prior)),
                            recent=sum(map(len, recent)), lessons=len(lessons), **predictions))
        recent += (lessons,)
    return outputs


def forecast(files):
    bank, seeds = [], set()

    def load(p):
        records = read(p)
        files.append(p)
        for r in records:
            assert r['seed'] not in seeds
            seeds.add(r['seed'])
        assert records[-1]['offer'] == 8
        return records

    for g in range(4):
        records = load(path(TRAIN, g))
        bank.append([observer.observe(views(r))[1] for r in records])
    forecasts = {}
    for name, source in PANELS.items():
        panels = []
        for g in range(4):
            prior = tuple(offer for j, group in enumerate(bank) if j != g for offer in group)
            panels.append(session(load(path(source, g)), prior, g, name == 'native'))
        forecasts[name] = panels
    return forecasts


def native_clock(record):
    """Grade only. Reconstruct velocity age and availability from CL1642 receipts."""
    clock = {}
    latest = None
    for row in record['trace']:
        obs = row['obs']
        now = obs['now']
        fresh = False
        for sample in obs['samples']:
            if sample is not None:
                latest = sample['t'] - .5
                assert latest <= now
                fresh = True
        age = now - latest if latest is not None else None
        if row['choice']:
            assert age is not None and age <= .12000001
        clock[now] = dict(active=bool(row['choice']), age=age, fresh=fresh, stopped=row['stopped'])
    for now, info in clock.items():
        info['next_velocity'] = next((t for t, q in clock.items() if t > now and q['fresh']), None)
    return clock


def unmask(frames, log):
    """The score sheet is opened only after completion of every prediction."""
    marks = list(frames)
    hidden = []
    for row in log:
        if row['remove']:
            i, = [i for i, f in enumerate(frames)
                  if (f.stamp, f.read) == (row['stamp'], row['read'])]
            assert frames[i].ball is None
            hidden.append(i)
            marks[i] = replace(frames[i], ball=row['mark'])
    return marks, hidden


def before_interruption(record, frames, hidden):
    """Timing check only. Discard every velocity from the masking point on."""
    if not hidden:
        return None
    assert all(i in hidden or i - 1 in hidden for i in range(hidden[0], hidden[-1] + 2))
    j = hidden[-1] + 1
    assert j + 1 >= len(frames) or frames[j + 1].read > frames[j].read
    samples = [(t['obs']['now'], s) for t in record['trace'] for s in t['obs']['samples']]
    latest = None
    for i in range(hidden[0]):
        read_at, s = samples[i]
        assert read_at == frames[i].read
        if s is not None:
            assert abs(s['t'] - .5 - frames[i].stamp) < 1.e-8
            latest = frames[i].stamp
    assert latest is not None
    return latest


def grade(forecasts, files):
    rows, missing = [], []
    for name, panels in forecasts.items():
        for g, session_rows in enumerate(panels):
            source = path(PANELS[name], g)
            records = read(source)
            if name == 'native':
                log_path = source.with_name(f'cost-cap-{g}.json')
                files.append(log_path)
                log = json.loads(log_path.read_bytes())
                assert log['pins'][str(source)] == sha256(source.read_bytes()).hexdigest()
                assert len(log['log']) == len(records)
            for n, (r, f) in enumerate(zip(records, session_rows, strict=True)):
                assert f['seed'] == r['seed']
                frames = views(r)
                if name == 'native':
                    frames, hidden = unmask(frames, log['log'][n])
                    clock = native_clock(r)
                else:
                    _, hidden = mask(frames, (r['offer'] + g) % 3)
                last = before_interruption(r, frames, hidden)
                for i in sorted(set(hidden + [j + 1 for j in hidden])):
                    case = dict(panel=name, g=g, seed=f['seed'], offer=f['offer'],
                                hold=f['offer'] == 8, i=i, removed=i in hidden)
                    if i >= len(frames):
                        missing.append(dict(**case, reason='end'))
                        continue
                    a, b = frames[i - 1:i + 1]
                    if not a.ball or not b.ball:
                        missing.append(dict(**case, reason='absent' if not b.ball else 'previous'))
                        continue
                    forecast, = [q for q in f['rows'] if q['i'] == i]
                    assert forecast['read'] == b.read and forecast['stamp'] == b.stamp
                    anchor = forecast['anchor']
                    assert anchor is None or (anchor not in hidden and anchor - 1 not in hidden)
                    delta = (a.ball[1] - b.ball[1]) / f['side']
                    past = None if anchor is None else (frames[anchor].ball[1] - b.ball[1]) / f['side']
                    prev = frames[i - 2].ball
                    descent = (a.ball[1] - prev[1]) / f['side'] >= .25 if prev else None
                    age = b.read - last
                    if name == 'native':
                        assert not clock[b.read]['fresh'] and abs(clock[b.read]['age'] - age) < 1.e-8
                    rows.append(dict(**case, rise=delta >= .25, change=delta, from_anchor=past,
                                     descent=descent, age=age,
                                     clock=clock[b.read] if name == 'native' else None, receipt=forecast))
    return rows, missing


def scores(rows):
    if not rows:
        return None
    methods = rows[0]['receipt']['predictions']
    target = [r['rise'] for r in rows]
    out = {}
    for method in methods:
        p = [r['receipt']['predictions'][method] for r in rows]
        decisions = [v > .5 for v in p]
        ok = [d == t for d, t in zip(decisions, target, strict=True)]
        full = [(r['receipt']['predictions']['carry'] > .5) == r['rise'] for r in rows]
        out[method] = dict(brier=mean((v - t)**2 for v, t in zip(p, target, strict=True)),
                           hits=sum(t and d for t, d in zip(target, decisions, strict=True)),
                           false=sum(not t and d for t, d in zip(target, decisions, strict=True)),
                           carry_gains=sum(a and not b for a, b in zip(full, ok, strict=True)),
                           carry_losses=sum(b and not a for a, b in zip(full, ok, strict=True)))
    return dict(n=len(rows), rises=sum(target), offers=len({r['seed'] for r in rows}),
                no_anchor=sum(r['receipt']['anchor'] is None for r in rows),
                no_wrist=sum(r['receipt']['hand'] is None for r in rows), models=out)


def summarize(rows):
    native = [r for r in rows if r['panel'] == 'native']
    test = [r for r in rows if not r['hold'] and r['panel'] != 'native']
    panels = dict(native=native, active=[r for r in native if r['clock']['active']],
                  test=test, after_down=[r for r in test if r['descent']],
                  within=[r for r in test if r['age'] <= .12000001],
                  expired=[r for r in test if r['age'] > .12000001],
                  hold=[r for r in rows if r['hold']],
                  first=[r for r in test if r['offer'] == 0],
                  later=[r for r in test if r['offer'] != 0],
                  hidden=[r for r in test if r['removed']],
                  returned=[r for r in test if not r['removed']])
    for name in PANELS:
        if name != 'native':
            panels[name] = [r for r in test if r['panel'] == name]
    for g in range(4):
        panels[f'omit{g}'] = [r for r in test if r['g'] != g]
    return {key: scores(batch) for key, batch in panels.items()}


def run():
    files = [ROOT / 'PROTOCOL.md', Path(__file__), Path(observer.__file__)]
    assert sha256(files[0].read_bytes()).hexdigest() == LOCK
    files.append(ROOT / 'AUDIT.md')
    assert sha256(files[-1].read_bytes()).hexdigest() == AUDIT
    forecasts = forecast(files)
    rows, missing = grade(forecasts, files)
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(pins=pins, forecasts=forecasts, rows=rows, missing=missing, stats=summarize(rows))


def main(dest=ROOT / 'results.json.gz'):
    report = run()
    encoded = json.dumps(report, allow_nan=False, separators=(',', ':')).encode()
    if dest.exists():
        assert gzip.decompress(dest.read_bytes()) == encoded
    else:
        with dest.open('xb') as f:
            f.write(gzip.compress(encoded, mtime=0))
    for key, s in report['stats'].items():
        if s:
            print(key, s['n'], s['rises'], s['no_anchor'], s['no_wrist'],
                  ' '.join(f"{k} {v['brier']:.3f}/{v['hits']}/{v['false']}"
                           for k, v in s['models'].items()))
    print('CPU seconds', round(process_time(), 3))


if __name__ == '__main__':
    main()
