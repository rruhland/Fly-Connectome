"""CL862. Camera bearing perturbation and public wrist visibility receipts."""
from contextlib import contextmanager
import csv
from dataclasses import replace
from hashlib import sha256
from itertools import groupby
import json
from math import cos, radians, sin
from pathlib import Path
from statistics import mean, median
import subprocess
from time import process_time
from unittest.mock import patch

ROOT = Path('artifacts/cl862_wrist_evidence')
DESK = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv'
BEARINGS = (0, -8, 8)
WINDOWS = ((0, 200), (200, 450), (0, 450), (450, 750))


def turn(lens, degrees):
    """Rotate along local image right, retaining optical center, up and focal length."""
    import numpy as np
    x, y, z = lens.axes
    c, s = cos(radians(degrees)), sin(radians(degrees))
    return replace(lens, axes=np.stack([c*x-s*z, y, s*x+c*z]))


def shifted(rig, degrees):
    if degrees == 0:
        return rig

    class Turned(type(rig)):
        def wrist(self, frame):
            return turn(super().wrist(frame), degrees)

    return Turned(**vars(rig))


@contextmanager
def stress(prior, degrees):
    """Simulation only. Enter inside the study's normal optics context."""
    original = prior.rig_for

    def optics(*args, **kw):
        rig, sensor = original(*args, **kw)
        return shifted(rig, degrees), sensor

    with patch.object(prior, 'rig_for', optics):
        yield


def real(raw):
    slots = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        slots.setdefault(int(r['id']), []).append((float(r['read_ms']), bool(int(r['wrist'])),
                                                 bool(r['ball_radius_ratio'])))
    return slots


def simulated(r):
    at = next((t['i']/30 for t in r['trace'] if t['started']), None)
    if at is None:
        return []
    # Round only to prevent representation errors at exact 200 ms boundaries.
    return [(round(1000*(d['gate']['read']-at), 6), bool(d['wrist'] and d['wrist']['ball']),
             bool(d['ball'])) for d in r['detections']]


def visibility(slots):
    def interval(lo, hi):
        data = {}
        for seed, rows in slots.items():
            pairs = [(w, s) for t, w, s in rows if lo <= t < hi]
            longest = max((len(list(g)) for w, g in groupby(pairs, key=lambda p: p[0]) if not w), default=0)
            data[str(seed)] = dict(n=len(pairs), missing=sum(not w for w, _ in pairs),
                                   side=sum(s for _, s in pairs), isolated=sum(s and not w for w, s in pairs),
                                   longest=longest, pattern=''.join(str(int(w)) for w, _ in pairs))
        return dict(n=sum(v['n'] for v in data.values()), missing=sum(v['missing'] for v in data.values()),
                    side=sum(v['side'] for v in data.values()), isolated=sum(v['isolated'] for v in data.values()),
                    longest=max(v['longest'] for v in data.values()), affected=sum(v['missing'] > 0 for v in data.values()),
                    represented=sum(v['n'] > 0 for v in data.values()), by_id=data)
    return {f'{a}-{b}': interval(a, b) for a, b in WINDOWS}


def sample_stamps(seed, now):
    import numpy as np
    rng = np.random.default_rng(seed+22)
    t = -.475+rng.uniform(0., .032)
    stamps = []
    while t+.001 <= now:
        stamps.append(float(t))
        t += .048 if rng.random() < .088 else .032
    return stamps


def observe(rig, sensor, world, r, cutoff):
    from .desk_cameras import Stream
    seed = r['seed']
    marks = [d['wrist']['stamp'] for d in r['detections'] if d['gate']['read'] <= cutoff and d['wrist']]
    stamps = sample_stamps(seed, cutoff)
    assert set(marks).issubset(set(stamps))
    camera = Stream(rig, sensor, True, seed+1)
    held, recent = [], []
    for i, t in enumerate(stamps):
        if i >= 5 and i < len(stamps)-9:
            continue
        camera.index = i
        mark = camera.track.locate(t, camera.image(t, world.sample))
        if i < 5:
            held.append(mark)
        if t in marks and cutoff-t <= .085:
            recent.append(dict(stamp=t, ball=mark))
    latest = next((w for w in reversed(recent) if w['ball']), None)
    return dict(held=held, recent=recent, latest=latest)


def replay(row, g, proc, case):
    from . import edge_visibility as edge
    seq = row['prefix']['prep']+row['trace']
    cmd = [row['sign'], edge.study.alternate(g), [r['issued'] for r in seq]]
    proc.stdin.write(json.dumps(cmd, allow_nan=False)+'\n')
    proc.stdin.flush()
    replies = json.loads(proc.stdout.readline())
    assert all(t['measured'] == reply[0] for t, reply in zip(seq, replies, strict=True))
    obs = case['views']['100']
    with (edge.study.view(g), patch.object(edge.sim.play.desk, 'World', edge.Crossings),
          edge.study.panel.study.ready.prepared(row['angle'], row['level'], row['prefix'])):
        rig, sensor = edge.sim.motor.prior.rig_for(row['mode'], row['flex'])
        world = edge.sim.play.desk.World(rig, row['seed'], 'drop')
        for t, (_, steps) in zip(row['trace'], replies[30:], strict=True):
            world.advance(t['i'], steps)
            if world.end:
                break
        assert world.end == row['end'] == 'edge' and world.hits == row['contacts']
        assert world.events[-1]['xy_mm'] == case['miss']['xy_mm']
        views = {}
        for degrees in BEARINGS:
            v = observe(shifted(rig, degrees), sensor, world, row, obs['now'])
            if not degrees:
                assert json.loads(json.dumps(v['latest'])) == obs['wrist']
            views[str(degrees)] = v
    return dict(seed=row['seed'], role=row['role'], longest=case['longest'], now=obs['now'],
                truth=case['miss']['xy_mm'][0], views=views)


def generate():
    from . import edge_visibility as edge
    import cv2
    cv2.setNumThreads(1)
    raw = subprocess.check_output(['git', 'show', DESK])
    original = (edge.ROOT/'results.json').read_bytes()
    data = json.loads(original)
    for path, digest in data['hashes'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    cases = {(r['seed'], r['role']): r for r in data['rows']}
    rows, slots = [], {}
    with subprocess.Popen(['node', '-e', edge.NODE], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for stream in edge.study.STREAMS:
            for g, args, _, _, old in edge.run.branches(stream):
                if old['level'] is None:
                    continue
                if old['role'] == 'recall':
                    slots[old['seed']] = simulated(old)
                key = old['seed'], old['role']
                if key not in cases:
                    continue
                row, _ = edge.source.extend(old, {})
                rows.append(replay(row, g, proc, cases.pop(key)))
                if len(rows) % 6 == 0:
                    print(len(rows), 'exits', process_time(), flush=True)
    assert not cases and len(rows) == 46 and len(slots) == 12
    return dict(pin=DESK, real_hash=sha256(raw).hexdigest(), cl860_hash=sha256(original).hexdigest(),
                real=visibility(real(raw)), simulated=visibility(slots), rows=rows)


def offset(held, latest, relative=False):
    """A detector-only comparison. No setup or evaluation metadata."""
    if not latest or not latest['ball']:
        return None
    u, _, radius = latest['ball']
    x = [mark[0] for mark in held if mark is not None]
    if radius <= 0 or (relative and len(x) < 3):
        return None
    return 20*(u-(median(x) if relative else 239.5))/radius


def metrics(rows, field):
    observed = [r for r in rows if r[field] is not None]
    correct = [r for r in observed if r[field]*r['truth'] > 0]
    wrong = [r for r in observed if r[field]*r['truth'] <= 0]
    errors = [r[field]-r['truth'] for r in observed]
    return dict(n=len(rows), seen=len(observed), correct=len(correct),
                wrong=[[r['seed'], r['role']] for r in wrong], seeds=sorted({r['seed'] for r in wrong}),
                mae=mean(map(abs, errors)) if errors else None,
                bias=mean(errors) if errors else None, worst=max(map(abs, errors), default=None))


def score(data):
    panels = {}
    for bearing in BEARINGS:
        subset = []
        for event in data['rows']:
            v = event['views'][str(bearing)]
            held, latest = v['held'], v['latest']
            subset.append(dict(seed=event['seed'], role=event['role'], truth=event['truth'],
                               long=event['longest'] >= 8,
                               midpoint=offset(held, latest), held=offset(held, latest, True)))
        def grade(field):
            all_scores = metrics(subset, field)
            large = metrics([r for r in subset if abs(r['truth']) >= 40], field)
            return dict(all=all_scores, large=large,
                        long=metrics([r for r in subset if r['long']], field),
                        passed=all_scores['correct'] >= .95*len(subset) and not large['wrong'])
        panels[str(bearing)] = dict(midpoint=grade('midpoint'), held=grade('held'), cases=subset)
    for group in panels.values():
        for k in ('midpoint', 'held'):
            same = [(u[k], v[k]) for u, v in zip(panels['0']['cases'], group['cases'], strict=True)
                    if u[k] is not None and v[k] is not None]
            group[k]['paired_change'] = mean(v-u for u, v in same) if same else None
    return panels


def report():
    raw = (ROOT/'receipts.json').read_bytes()
    data = json.loads(raw)
    return dict(hash=sha256(raw).hexdigest(), real=data['real'], simulated=data['simulated'], panels=score(data))


if __name__ == '__main__':
    import resource
    start = process_time()
    results = generate()
    (ROOT/'receipts.json').write_text(json.dumps(results, separators=(',', ':'), allow_nan=False)+'\n')
    (ROOT/'results.json').write_text(json.dumps(report(), indent=2, allow_nan=False)+'\n')
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    print('Python', process_time()-start, 'child', child.ru_utime+child.ru_stime)
