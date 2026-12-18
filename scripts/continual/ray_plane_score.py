"""CL472. Predict before testing the cross-view constraint."""
import json
from pathlib import Path
import sys
from time import process_time, perf_counter_ns
import numpy as np
from . import ray_plane, wrist_drift_score as prior

ROOT = Path('artifacts/cl472_ray_plane')
ROLES = ('plane', 'reset', 'range', 'fixed', 'rolling')


def sequence(streams, angles, role, times):
    model = ray_plane.Selector(role != 'range')
    if role in ('fixed', 'rolling'):
        model = prior.drift.Drift(0 if role == 'fixed' else 5)
    outputs = []
    for j, flip in zip((0, 1, 1, 0), (1, 1, -1, 1), strict=True):
        error = flip * np.deg2rad(angles)
        injected = prior.drift.turn(error)
        if role == 'reset':
            model = ray_plane.Selector()
        model.start()
        frames = []
        for i, (a, outer, single, b, eye, rotation, local) in enumerate(streams[j]):
            registered = injected @ rotation
            start = perf_counter_ns()
            point, pair, used = model.observe(a, outer, single, b, eye, registered, local)
            if role == 'plane':
                times.append((perf_counter_ns()-start)*1.e-6)
            if point is not None:
                frames.append((i, point, pair, used))
        learner = getattr(model, 'model', model)
        outputs.append((j, frames, np.rad2deg(learner.estimate()-error).tolist()))
    return outputs


def passes(rows):
    pooled = rows['pooled']
    return (all(rows[s]['plane']['legs'][1]['first_mm'] < rows[s]['reset']['legs'][1]['first_mm']
                for s in ('1', '-1'))
            and rows['0']['plane']['all_mm'][1] <= rows['0']['fixed']['all_mm'][1]+1
            and all(a < b for a, b in zip(pooled['plane'], pooled['fixed']))
            and pooled['plane'][1] < pooled['range'][1])


def report(roots):
    assert len(roots) == 2
    start = process_time()
    study = prior.capture.study
    old = json.loads((prior.ROOT/'results.json').read_text())
    pins = old['pins']
    assert all(study.snapshot.digest(Path(f)) == v for f, v in pins.items())
    for f in (Path(__file__), Path(ray_plane.__file__), ROOT/'PROTOCOL.md', prior.ROOT/'results.json'):
        pins[str(f.resolve().relative_to(Path.cwd()))] = study.snapshot.digest(f)
    streams = [prior.extract(root, prior.capture.audit.load(study.ROOT/f'online-{i}.json.gz')[0]['record'])
               for i, root in enumerate(roots)]
    times = []
    angles = {'1': [2., -1.5], '-1': [-2., 1.5], '2': [1.5, 2.], '-2': [-1.5, -2.], '0': [0., 0.]}
    guesses = {s: {r: sequence(streams, v, r, times) for r in ROLES} for s, v in angles.items()}
    truth = [np.asarray(json.loads((root/'truth.json').read_text())) for root in roots]
    rows = {s: {r: prior.grade(seq, truth) for r, seq in runs.items()} for s, runs in guesses.items()}
    for s in ('1', '-1', '0'):
        for r in ('rolling', 'fixed'):
            assert rows[s][r] == old['rows'][s][r]
    for s, runs in rows.items():
        print(s, [(r, *np.round(g['all_mm'], 3), round(g['legs'][1]['first_mm'], 3)) for r, g in runs.items()])
    rows['pooled'] = {r: prior.grade([leg for s in angles if s != '0' for leg in guesses[s][r]], truth)['all_mm']
                      for r in ROLES}
    result = dict(rows=rows, passed=passes(rows), pins=pins, cpu=process_time()-start,
                  correction_ms=np.percentile(times, [50, 95, 99, 100]).tolist())
    print(rows['pooled'], result['passed'], result['cpu'], result['correction_ms'])
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    report(list(map(Path, sys.argv[1:])))
