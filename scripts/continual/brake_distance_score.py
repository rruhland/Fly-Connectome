"""CL1595. Prequential grading and separate retrospective reversal checks."""
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import brake_distance as method, hold_forecast as logs, servo_profile
from .brake_distance import Brake, Local, STEP, forecast, quantile

ROOT = Path('artifacts/cl1595_brake_distance')
REF = ROOT.parent/'cl1406_servo_distribution/results.json'


def paths():
    return [ROOT/'PROTOCOL.md', Path(__file__), Path(method.__file__), Path(logs.__file__),
            REF, servo_profile.PRIOR, *(Path(__file__).with_name(f'{name}.py')
            for name in ('cross_axis', 'servo_profile', 'servo_state', 'feedback_motion',
                         'servo_distribution'))]


def predictions(tapes, split, mode):
    # One independently timed pass for each base learner. Share a continuously
    # updating base between ablations that require exactly the same samples.
    base = Local()
    models = dict(carry=Brake(), velocity=Brake(velocity_only=True), lag0=Brake(lag=0),
                  lag2=Brake(lag=2), no_offset=Brake(offset=False), nominal=Brake(timed=False),
                  average=Brake(smooth=True)) if mode == 'live' else {mode: Brake()}
    for j, (key, tape) in enumerate(tapes):
        if j < split and mode in ('cold', 'reset'):
            continue
        if mode == 'reset':
            base = Local()
            models[mode] = Brake()
        if mode == 'live' and j == split:
            models['fixed_brake'] = deepcopy(models['carry'])
            models['new_brake'] = Brake()
        if mode == 'live' and j >= split:
            models['reset_brake'] = Brake()
        base.reset()
        for model in models.values():
            model.reset()
        for i, (stamp, u, q) in enumerate(tape):
            if mode == 'counts':
                u, q = [np.rint(np.asarray(x)/STEP)*STEP for x in (u, q)]
            learn = mode != 'fixed' or j < split
            samples, weights = base.tick(u, q, learn)
            median = quantile(samples, weights, .5)
            shifts = {'base': np.zeros(3)} if mode == 'live' else {}
            detail = None
            for name, model in models.items():
                x = model.tick(stamp, np.asarray(u)/STEP, np.asarray(q)/STEP, median,
                               learn and name != 'fixed_brake')
                shifts[name] = x['shift']
                if name == 'carry':
                    detail = x
                if mode == 'counts':
                    shifts['counts_base'] = np.zeros(3)
            if j >= split and i+1 < len(tape):
                pairs = forecast(samples, weights, base.velocity, shifts)
                for axis in range(3):
                    fields = {name: values[axis].tolist() for name, values in pairs.items()}
                    yield (key, i+1, axis), fields, (
                        {name: float(v[axis]) for name, v in detail.items()} if detail else {})


def reversal(x, y, threshold=2):
    return bool(x*y < 0 and min(abs(round(x)), abs(round(y))) >= threshold)


def context(tape, i, axis):
    """Only for grading. i is the central read, predicting the change to i+1."""
    t, u, q = map(np.asarray, zip(*tape, strict=True))
    q = np.rint(q[:, axis]/STEP).astype(int)
    seq = [int(q[k]-q[k-1]) if 0 < k < len(q) else None for k in range(i-1, i+3)]
    a, b = seq[1:3]
    both = i >= 2 and i + 2 < len(q)
    two = [int(q[i]-q[i-2]), int(q[i+2]-q[i])] if both else None
    # The first hold comparison is to the request just before the window.
    held = bool((u[i-2:i+2] == u[i-3]).all()) if both and i >= 3 else None
    return dict(adjacent=seq, two=two, two_reversal=reversal(*two) if both else None,
                held_through=held, held_next=bool((u[i+1] == u[i]).all()) if i+2 < len(q) else None,
                survives_one_count=all(reversal(a+h, b-h) for h in (-1, 1)),
                intervals_ms=[float(t[i]-t[i-1]), float(t[i+1]-t[i])])


def replay(tapes, split, raw):
    wrote = {}
    for row in csv.DictReader(StringIO(raw)):
        wrote.setdefault(row['id'], []).append(int(row['wrote']))
    streams = [predictions(tapes, split, mode) for mode in ('live', 'fixed', 'cold', 'reset', 'counts')]
    lookup = dict(tapes)
    rows = []
    for batch in zip(*streams, strict=True):
        idx, p, detail = batch[0]
        for key, extra, _ in batch[1:]:
            assert key == idx
            p.update(extra)
        key, read, axis = idx
        tape = lookup[key]
        i = read-1
        _, u, q = tape[i]
        previous = (q[axis]-tape[i-1][2][axis])/STEP if i else 0.
        change = (tape[read][2][axis]-q[axis])/STEP
        turns = reversal(previous, change)
        rows.append(dict(id=key, t=read, axis=axis, previous=previous, change=change,
                         held=bool(i and u == tape[i-1][1]), wrote=wrote[key][i],
                         eligible=abs(round(previous)) >= 2, turn=turns, predictions=p,
                         features=detail, event=context(tape, i, axis) if turns else None))
    return rows


def match_archive(rows, ref):
    for row, old in zip(rows, ref['sets']['resumed']['rows'], strict=True):
        assert all(row[k] == old[k] for k in ('id', 't', 'axis', 'held', 'eligible'))
        assert row['turn'] == (old['eligible'] and old['actual'])
        np.testing.assert_allclose([row['previous'], row['change'], *row['predictions']['base']],
                                   [old['previous'], old['change'], old['local'][0], old['local'][3]],
                                   rtol=0., atol=1.e-10)


def precision(y, confidence):
    """Average precision using whole tied sets, high scores first."""
    if not any(y):
        return None
    y, confidence = np.asarray(y, bool), np.asarray(confidence)
    order = np.argsort(-confidence, kind='stable')
    end = np.r_[np.diff(confidence[order]) != 0, True]
    hits = np.cumsum(y[order])[end]
    included = np.arange(1, len(y)+1)[end]
    return float(((hits/included) @ np.diff(np.r_[0, hits])) / hits[-1])


def scores(rows):
    prev = np.array([r['previous'] for r in rows])
    y = np.array([r['change'] for r in rows])
    active = np.array([r['eligible'] for r in rows])
    turn = np.array([r['turn'] for r in rows])
    out = dict(n=len(rows), eligible=int(active.sum()), turns=int(turn.sum()), estimates={})
    unchanged = np.array([r['predictions']['base'][1] >= .5 for r in rows])
    for name in rows[0]['predictions']:
        p, risk = np.array([r['predictions'][name] for r in rows]).T
        call = risk >= .5
        point = (abs(p) >= 2) & (p*prev < 0)
        mae = float(abs(p-y).mean()*STEP)
        out['estimates'][name] = dict(mae=mae,
            integer_mae=float(abs(p-np.rint(y)).mean()*STEP),
            brier=float(((risk[active]-turn[active])**2).mean()) if active.any() else None,
            precision=precision(turn[active], risk[active]),
            correct=int((call & turn).sum()), false=int((active & call & ~turn).sum()),
            displaced=int((unchanged & ~call & turn).sum()),
            point_correct=int((point & turn).sum()), point_false=int((active & point & ~turn).sum()))
    out['rank'] = {k: precision(turn[active], np.array([extract(r) for r in rows])[active])
                   for k, extract in [('pressure', lambda r: abs(r['features']['pressure'])),
                                      ('proximity', lambda r: -r['features']['d']),
                                      ('speed', lambda r: abs(r['features']['v']))]}
    return out


def summarize(rows):
    held = [r for r in rows if r['held']]
    groups = dict(all=rows, held=held, changed=[r for r in rows if not r['held']],
                  opening=[r for r in rows if r['t'] <= 5],
                  held_negative_shoulder=[r for r in held if r['axis'] == 0 and r['previous'] < 0],
                  held_wrote=[r for r in held if r['wrote']],
                  held_no_write=[r for r in held if not r['wrote']])
    groups.update({axis: [r for r in rows if r['axis'] == i] for i, axis in enumerate(logs.AXES)})
    keys = sorted(set(r['id'] for r in rows))
    groups.update({k: [r for r in rows if r['id'] == k] for k in keys})
    summary = {k: scores(v) for k, v in groups.items()}
    sensitivity = {}
    for name in ('held', 'all'):
        sample = groups[name]
        thresholds = {}
        for n in (1, 2, 3):
            elig = [r for r in sample if abs(round(r['previous'])) >= n]
            turns = [r for r in elig if reversal(r['previous'], r['change'], n)]
            thresholds[n] = dict(eligible=len(elig), events=len(turns), by_axis=[
                sum(r['axis'] == axis for r in turns) for axis in range(3)])
        gains = {}
        for k in keys:
            reduced = scores([r for r in sample if r['id'] != k])['estimates']
            gains[k] = reduced['base']['mae'] - reduced['carry']['mae']
        sensitivity[name] = dict(thresholds=thresholds, gain_omitting=gains)
    return summary, sensitivity


def main():
    start = process_time()
    raw = logs.recorded()
    digest = sha256(raw.encode()).hexdigest()
    ref = json.loads(REF.read_bytes())
    assert digest == ref['digest']
    tapes = list(logs.read(StringIO(raw)))
    assert [k for k, _ in tapes] == [str(i) for i in range(41, 59)]
    rows = replay(tapes, 10, raw)
    match_archive(rows, ref)
    stats, audit = summarize(rows)
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in paths()}
    pins[logs.SOURCE] = digest
    result = dict(pins=pins, rows=rows, stats=stats, audit=audit, cpu=process_time()-start)
    data = gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(data)
    print(len(rows), 'readings, CPU', result['cpu'])
    print(stats['held']['estimates']['carry'])


if __name__ == '__main__':
    main()
