"""CL1599. Chronological trajectory memory and separate retrospective grading."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import cross_axis, hold_forecast as logs, turn_lead as method
from .turn_lead import History, STEP, alerts, grade, predict

ROOT = Path('artifacts/cl1599_turn_lead')
OLD = ROOT.parent/'cl1595_brake_distance/results.json.gz'


def record(stream, frame, axis, mode, split):
    blocked = ()
    if mode == 'fixed':
        blocked = range(split, stream.number+1)
    elif mode == 'cold':
        blocked = range(split)
    elif mode == 'reset':
        blocked = range(stream.number)
    elif mode == 'omit':
        blocked = (split, split+1)
    return predict(frame, stream.completed, axis, kind=mode, exclude=blocked,
                   shift={'up': 1, 'down': -1}.get(mode, 0))


def stream(tapes, split):
    ordinary, decimal, direct = History(), History(integer=False), History(center=True)
    for j, (key, tape) in enumerate(tapes):
        for model in (ordinary, decimal, direct):
            model.start()
        for read, receipt in enumerate(tape):
            frame = ordinary.tick(*receipt)
            raw = decimal.tick(*receipt)
            center = direct.tick(*receipt)
            if j < split:
                continue
            for axis in range(3):
                if frame:
                    values = {name: record(ordinary, frame, axis, name, split) for name in (
                        'carry', 'raw', 'fixed', 'cold', 'reset', 'reverse', 'clock',
                        'up', 'down', 'omit')}
                    values['decimal'] = record(decimal, raw, axis, 'decimal', split)
                    v = frame.known[axis]
                    values['still'] = np.array([[v, 0.]]), np.ones(1), []
                    values['velocity'] = np.array([[2*v, 2*v]]), np.ones(1), []
                    yield (key, read+1, axis), values
                if center:
                    yield (key, read, axis), {'direct': record(direct, center, axis, 'direct', split)}


def replay(tapes, split):
    # No outcomes or future commands passed to model.stream. Complete the full
    # pass before looking up an event, selected window, or ground truth.
    predictions = {}
    for key, forecasts in stream(tapes, split):
        predictions.setdefault(key, {}).update(forecasts)
    rows, missing = [], []
    for j, (key, tape) in enumerate(tapes):
        if j < split:
            continue
        t, u, q = map(np.asarray, zip(*tape, strict=True))
        q, u = np.rint(q/STEP).astype(int), np.rint(u/STEP).astype(int)
        for i in range(2, len(tape)+1):
            for axis in range(3):
                idx = key, i, axis
                pred = predictions[idx]
                if i+2 >= len(tape):
                    missing.append(idx)
                    continue
                y = np.array([q[i, axis]-q[i-2, axis], q[i+2, axis]-q[i, axis]])
                scores = {name: grade(draws, weights, y) for name, (draws, weights, _) in pred.items()}
                details = []
                for w, pair, (number, read, distance, ratio) in zip(
                        pred['carry'][1], pred['carry'][0], pred['carry'][2]):
                    assert number < j or (number == j and read+3 <= i-1)
                    details.append(dict(id=tapes[number][0], read=read, candidate=pair.tolist(),
                                        distance=distance, ratio=ratio, weight=float(w)))
                rows.append(dict(id=key, i=i, axis=axis, observed=y.tolist(),
                                 event=bool(alerts(y[None])[0]), held=bool((u[i] == u[i-1]).all()),
                                 follow=bool((u[i-1:i+2] == u[i-1]).all()),
                                 unchanged=bool((u[i-2:i+2] == u[i-2]).all()),
                                 lead_ms=float(t[i]-t[i-1]), endpoint_ms=float(t[i+2]-t[i-1]),
                                 scores=scores, donors=details))
    return rows, missing


def adjacent(rows):
    # This is a tolerance check. One alert can cover two adjacent events.
    events = {(r['id'], r['axis'], r['i']) for r in rows if r['event']}
    calls = {(r['id'], r['axis'], r['i']) for r in rows if r['scores']['carry']['risk'] >= .5}

    def covered(entries, other):
        return sum(any((k, a, i+h) in other for h in (-1, 0, 1)) for k, a, i in entries)

    return dict(covered=covered(events, calls), near=covered(calls, events), calls=len(calls),
                events=len(events), runs=sum((k, a, i-1) not in events for k, a, i in events),
                alerts=sum((k, a, i-1) not in calls for k, a, i in calls))


def summarize(rows):
    if not rows:
        return dict(n=0)
    y = np.array([r['event'] for r in rows])
    g = np.array([r['observed'] for r in rows])
    est = {}
    for name in rows[0]['scores']:
        vs = [r['scores'][name] for r in rows]
        e = np.array([v['estimate'] for v in vs]) - g
        risk = np.array([v['risk'] for v in vs])
        called = risk >= .5
        est[name] = dict(energy=float(np.mean([v['energy'] for v in vs])),
                         mae=abs(e).mean(0).tolist(), brier=float(((risk-y)**2).mean()),
                         correct=int((called & y).sum()), false=int((called & ~y).sum()))
    return dict(n=len(rows), turns=int(y.sum()), estimates=est)


def summary(rows, prior):
    keys = sorted(set(r['id'] for r in rows))
    ids = {(r['id'], r['t']-1, r['axis']) for r in prior if r['held'] and r['turn']}
    known = [r for r in rows if (r['id'], r['i'], r['axis']) in ids]
    assert len(known) == len(ids) == 3 and all(r['event'] for r in known)
    groups = dict(all=rows, opening=[r for r in rows if r['i'] <= 6],
                  held=[r for r in rows if r['held']], follow=[r for r in rows if r['follow']],
                  unchanged=[r for r in rows if r['unchanged']], known=known,
                  other=[r for r in rows if r not in known], later=[r for r in rows if r['id'] in keys[2:]])
    groups.update({key: [r for r in rows if r['id'] == key] for key in keys})
    groups.update({axis: [r for r in rows if r['axis'] == j] for j, axis in enumerate(logs.AXES)})
    stats = {name: summarize(group) for name, group in groups.items()}
    drop = {}
    for key in keys:
        s = summarize([r for r in rows if r['id'] != key])['estimates']
        drop[key] = {m: s['raw'][m]-s['carry'][m] for m in ('energy', 'brier')}
    times = {field: np.percentile([r[field] for r in rows], [0, 50, 100]).tolist()
             for field in ('lead_ms', 'endpoint_ms')}
    return dict(stats=stats, omitted=drop, timing=times, adjacent=adjacent(rows),
                known=sorted(ids))


def main():
    start = process_time()
    raw = logs.recorded()
    digest = sha256(raw.encode()).hexdigest()
    old = json.loads(gzip.decompress(OLD.read_bytes()))
    assert digest == old['pins'][logs.SOURCE]
    paths = [ROOT/'PROTOCOL.md', OLD, Path(logs.__file__), Path(cross_axis.__file__),
             Path(__file__), Path(method.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in paths}
    pins[logs.SOURCE] = digest
    tapes = list(logs.read(StringIO(raw)))
    assert [k for k, _ in tapes] == [str(i) for i in range(41, 59)]
    rows, missing = replay(tapes, 10)
    report = summary(rows, old['rows'])
    out = dict(**report, pins=pins, rows=rows, missing=missing, cpu=process_time()-start)
    data = gzip.compress(json.dumps(out, allow_nan=False).encode(), mtime=0)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(data)
    print(report['adjacent'], out['cpu'])


if __name__ == '__main__':
    main()
