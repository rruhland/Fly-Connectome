"""CL471. Grade changed calibration on previously captured simulation RGB."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time, perf_counter_ns
import numpy as np
from . import staggered_capture as capture, wrist_drift as drift

ROOT = Path('artifacts/cl471_wrist_drift')
ROLES = ('rolling', 'unlimited', 'reset', 'fixed', 'outside')


def extract(root, original):
    rows = json.loads((root/'frames.json').read_text())
    digest = sha256()
    stream = []
    last = None
    for r in rows:
        assert drift.probe.validate(r, last) is None
        last = r
        frames = np.load(root/r['file'], allow_pickle=False)
        digest.update(frames.tobytes())
        stream.append(drift.features(r, frames))
    ticks = original['stats']['ticks']
    assert len(stream) == (ticks-1)//2
    tail = f'{len(stream)*2}.npy' if ticks%2 == 0 else 'tail.npy'
    digest.update(np.load(root/tail, allow_pickle=False).tobytes())
    assert digest.hexdigest() == original['capture_sha256']
    return stream


def sequence(streams, sign, role, times):
    memory = drift.Drift({'unlimited': None, 'fixed': 0, 'outside': 0}.get(role, 5))
    outputs = []
    for j, flip in zip((0, 1, 1, 0), (1, 1, -1, 1), strict=True):
        error = sign * flip * np.deg2rad([2., -1.5])
        injected = drift.turn(error)
        if role == 'reset':
            memory = drift.Drift()
        memory.start()
        frames = []
        for i, (a, outer, single, b, eye, rotation, local) in enumerate(streams[j]):
            registered = injected @ rotation
            start = perf_counter_ns()
            point, pair, used = memory.observe(a, outer, single, b, eye, registered, local)
            if role == 'rolling':
                times.append((perf_counter_ns()-start)*1.e-6)
            if role == 'outside':
                point, used = single, False
            if point is not None:
                frames.append((i, point, pair, used))
        outputs.append((j, frames, np.rad2deg(memory.estimate()-error).tolist()))
    return outputs


def grade(seq, truth):
    def stats(x):
        return np.percentile(x, [50, 95]).tolist() if len(x) else None
    all_errors = []
    legs = []
    for j, frames, bias in seq:
        errors = [float(np.linalg.norm(p-truth[j][i])*1000) for i, p, _, _ in frames]
        all_errors.extend(errors)
        first = next(k for k, f in enumerate(frames) if f[2])
        early = [e for f, e in zip(frames, errors) if f[0] <= 6]
        legs.append(dict(count=len(frames), pairs=sum(f[2] for f in frames),
                         used=sum(f[3] for f in frames), first_index=frames[first][0],
                         first_mm=errors[first], early_mm=stats(early), all_mm=stats(errors),
                         end_bias_deg=bias))
    return dict(legs=legs, all_mm=stats(all_errors))


def passes(result):
    if result['0']['rolling']['all_mm'][1] > result['0']['fixed']['all_mm'][1]+1:
        return False
    for sign in ('1', '-1'):
        row = result[sign]
        roll = row['rolling']
        if not (roll['legs'][1]['first_mm'] < row['reset']['legs'][1]['first_mm']
                and all(a < b for a, b in zip(roll['all_mm'], row['fixed']['all_mm']))
                and roll['legs'][2]['all_mm'][0] < row['unlimited']['legs'][2]['all_mm'][0]):
            return False
    return True


def report(roots):
    assert len(roots) == 2
    start = process_time()
    vision = drift.probe.vision
    files = [ROOT/'PROTOCOL.md', Path(__file__), Path(vision.fast_white.__file__).with_suffix('.cpp'),
             Path('scripts/experimental/tt1061_wrist_bounce.py'), Path('scripts/experimental/tt1050_wrist.py')]
    files.extend(Path(m.__file__) for m in (capture, drift, drift.probe, vision, drift.probe.old, vision.fast_white))
    streams = []
    for i, root in enumerate(roots):
        source = capture.study.ROOT/f'online-{i}.json.gz'
        files.append(source)
        streams.append(extract(root, capture.audit.load(source)[0]['record']))
    times = []
    guesses = {str(s): {r: sequence(streams, s, r, times) for r in ROLES} for s in (1, -1, 0)}
    truth = [np.asarray(json.loads((root/'truth.json').read_text())) for root in roots]
    assert list(map(len, truth)) == list(map(len, streams))
    rows = {s: {r: grade(seq, truth) for r, seq in runs.items()} for s, runs in guesses.items()}
    for s, runs in rows.items():
        for r, g in runs.items():
            print(s, r, np.round(g['all_mm'], 3), *[np.round([v['first_mm'], *v['all_mm']], 2) for v in g['legs']])
    pins = {str(p.resolve().relative_to(Path.cwd())): capture.study.snapshot.digest(p) for p in files}
    result = dict(rows=rows, passed=passes(rows), pins=pins, cpu=process_time()-start,
                  correction_ms=np.percentile(times, [50, 95, 99, 100]).tolist())
    print(result['passed'], result['cpu'], result['correction_ms'])
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    report(list(map(Path, sys.argv[1:])))
