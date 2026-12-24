"""CL795. Exploratory comparison of observed desk landmarks on fixed histories."""
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter, process_time

ROOT = Path('artifacts/cl795_desk_landmarks')
DESK = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv'
PANEL = '4d7e9272ce5f298d30d167d5e449ce2cba926cb9:artifacts/cl791_ball_replication/results.json'
LIMITS = (2.5, 3., 3.8, 4.5)


@dataclass(frozen=True)
class Mark:
    frame: float  # Host stamp in milliseconds, relative to the activation read.
    read: float
    gap: float | None
    dx: float | None


def sim_marks(detections):
    """Use the first five consecutive ball and face marks for the held scale."""
    held = []
    begin = None
    for d in detections:
        if d['gate']['verified']:
            begin = d['gate']['read']
            break
        if len(held) < 5:
            if d['ball'] and d['face']:
                held.append(d['ball'][2])
            else:
                held.clear()
    if begin is None or len(held) < 5 or median(held) <= 0:
        return []
    radius = median(held)
    marks = []
    for d in detections:
        gate, ball, face = d['gate'], d['ball'], d['face']
        if gate['read'] < begin:
            continue
        gap = dx = None
        if ball and face:
            gap = (face[1] - ball[1]) / radius
            dx = (ball[0] - face[0]) / radius
        marks.append(Mark(1000*(gate['stamp']-begin), 1000*(gate['read']-begin), gap, dx))
    return marks


def landmarks(marks, limit=3.8, *, adjacent=False):
    """Retrospective only. Each low uses its next valid frame for confirmation."""
    valid = [(i, p) for i, p in enumerate(marks) if p.gap is not None and p.dx is not None]
    lows = []
    for j in range(1, len(valid)-1):
        left, a = valid[j-1]
        _, b = valid[j]
        right, c = valid[j+1]
        if adjacent and (right != left+2 or max(b.frame-a.frame, c.frame-b.frame) > 50):
            continue
        if b.gap < min(a.gap, c.gap, limit):
            lows.append(j)
            if len(lows) == 2:
                break
    if len(lows) != 2:
        return None
    i, j = lows
    a, b = valid[i][1], valid[j][1]
    return dict(first_ms=a.frame, second_ms=b.frame, interval_ms=b.frame-a.frame,
                read_interval_ms=b.read-a.read, drift_r=b.dx-a.dx,
                rise_r=max(p.gap for _, p in valid[i:j+1])-a.gap)


def sim_landmarks(detections, limit=3.8):
    """Score a CL791-style row's detections. Return None for an unavailable pair."""
    return landmarks(sim_marks(detections), limit)


def first_rises(detections, hide=None):
    """Read times of one and two successive rising table differences, in seconds."""
    first = second = previous = None
    rising = False
    for i, d in enumerate(detections):
        gate, ball = d['gate'], d['ball']
        if i == hide or not ball:
            previous = None
            rising = False
            continue
        t = gate['stamp']
        up = bool(previous and 0 < t-previous[0] <= .085 and ball[1] < previous[1])
        if gate['verified'] and up:
            if first is None:
                first = i, gate['read']
            if rising:
                second = gate['read']
                break
        previous = t, ball[1]
        rising = up
    return first, second


def stress(row):
    """Rescore image availability only. Original simulated collision stays fixed."""
    d = row['detections']
    first, _ = first_rises(d)
    if not first or len(row['contacts']) < 2:
        raise ValueError('CL791 requires a visible rise and second collision for this diagnostic')
    target = row['contacts'][1]['time']
    out = {}
    for name, hide in [('original', None), ('before', first[0]-1), ('first', first[0])]:
        one, two = first_rises(d, hide)
        out[name] = [None if t is None or t >= target else 1000*(target-t)
                     for t in (one[1] if one else None, two)]
    return out


def summarize_stress(rows):
    result = {}
    for name in ('original', 'before', 'first'):
        stats = []
        for j in (0, 1):
            leads = [r[name][j] for r in rows if r[name][j] is not None]
            stats.append(dict(seen=len(leads), by100=sum(t >= 100-1.e-7 for t in leads),
                              median_ms=median(leads) if leads else None))
        result[name] = stats
    return dict(n=len(rows), **result)


def summary(pairs):
    valid = [r for r in pairs if r]
    result = dict(n=len(pairs), pairs=len(valid), positive=sum(r['drift_r'] > 0 for r in valid))
    if valid:
        for key in ('interval_ms', 'read_interval_ms', 'drift_r', 'rise_r'):
            x = [r[key] for r in valid]
            result[key] = [min(x), median(x), max(x)]
        result['max_abs_r'] = max(abs(r['drift_r']) for r in valid)
    return result


def compare(real, simulated, limit=3.8, *, adjacent=False, keep_order=False):
    def extract(m):
        pair = landmarks(m, limit, adjacent=adjacent)
        if keep_order and pair != landmarks(m, limit):
            return None
        return pair
    d, s = [[extract(m) for m in rows] for rows in (real, simulated)]
    measured, model = summary(d), summary(s)
    return dict(desk=measured, simulated=model,
                shorter=sum(r['interval_ms'] < model['interval_ms'][0]-1.e-7 for r in d if r),
                farther=sum(abs(r['drift_r']) > model['max_abs_r'] for r in d if r))


def cadence(traces):
    windows = [[p for p in marks if 0 <= p.read < 450] for marks in traces]
    spans = [b.frame-a.frame for w in windows for a, b in zip(w, w[1:])]
    return dict(intervals=len(spans), near32=sum(abs(t-32) < .5 for t in spans),
                median_ms=median(spans), at_read_ms=median(p.read-p.frame for w in windows for p in w))


def report():
    raw = subprocess.check_output(['git', 'show', DESK])
    physical = {i: [] for i in range(51, 59)}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        if float(r['read_ms']) >= 0:
            physical[int(r['id'])].append(Mark(float(r['frame_ms']), float(r['read_ms']),
                                                *[float(r[k]) if r[k] else None for k in ('gap_r', 'dx_r')]))
    hashes = json.loads(subprocess.check_output(['git', 'show', PANEL]))['hashes']
    used = {DESK: sha256(raw).hexdigest()}
    simulated, rows = [], []
    for group in range(8):
        path = f'artifacts/cl791_ball_replication/plain-{group}.json.gz'
        data = Path(path).read_bytes()
        used[path] = sha256(data).hexdigest()
        if used[path] != hashes[path]:
            raise ValueError(f'Changed input {path}')
        for r in json.loads(gzip.decompress(data)):
            marks = sim_marks(r['detections'])
            simulated.append(marks)
            rows.append(dict(seed=r['seed'], group=group, mode=r['mode'], level=r['level'],
                             pair=landmarks(marks), lead_ms=stress(r)))
    real = list(physical.values())
    check = {str(limit): compare(real, simulated, limit) for limit in LIMITS}
    check['adjacent'] = compare(real, simulated, adjacent=True)
    check['adjacent_same_pair'] = compare(real, simulated, adjacent=True, keep_order=True)
    by_mode = {mode: cadence([m for m, r in zip(simulated, rows, strict=True) if r['mode'] == mode])
               for mode in ('roll', 'slow')}
    sensitivity = {name: summarize_stress([r['lead_ms'] for r in rows if not level or r['level'] == level])
                   for name, level in [('all', None), ('low', .70), ('high', .84)]}
    return dict(manifest=PANEL, hashes=used, comparisons=check, cadence=dict(desk=cadence(real), **by_mode),
                sensitivity=sensitivity, desk={str(i): landmarks(m) for i, m in physical.items()}, rows=rows)


if __name__ == '__main__':
    start, wall = process_time(), perf_counter()
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('CPU seconds', process_time()-start, 'wall seconds', perf_counter()-wall)
