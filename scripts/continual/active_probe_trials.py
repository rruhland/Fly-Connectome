"""CL389. Matched 45-tick idle camera-free native prefixes, then offline scoring."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns, process_time
from unittest.mock import patch
import numpy as np

from . import active_probe as probe

ROOT = Path('artifacts/cl389_active_probe')
HISTORY = Path('artifacts/cl328_active_switch/live-0.json.gz')
TAPES = Path('artifacts/cl324_joint_coupling/case-0.json.gz')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture(a, guard, far_command, point, ready, limits, transform, idle):
    import mujoco
    a.launch(point['shot'], card=point['card'])
    a.partner.reset(seed=point['card']['seed'])
    data = mujoco.MjData(guard.model)
    stride, lo, hi = limits
    u = np.zeros((probe.STOP, 5)) if idle else probe.commands()
    delivered = u @ transform.T
    ref = ready + stride * np.cumsum(delivered, axis=0)
    clipped = (abs(u).max() > .8 or abs(delivered).max() > .8 or
               np.any(ref < lo - 1e-12) or np.any(ref > hi + 1e-12))
    counts, closest, violations = [], [], []
    for tick in range(probe.STOP + 1):
        if tick:
            cmd = np.r_[np.clip(delivered[tick - 1], -.8, .8), 0.]
            _, _, done, limit, _ = a.exchange(cmd, far_command)
            assert not done and not limit
        if idle:
            np.testing.assert_array_equal(a.joints[:5], point['obs'][tick][2])
        counts.append(np.rint(a.joints[:5] / probe.COUNT).astype(int).tolist())
        data.qpos[:] = a.data.qpos
        mujoco.mj_forward(guard.model, data)
        checks = list(guard.distances(data, horizon=.025, update=False))
        closest.append(min(checks, key=lambda row: row[2]))
        violations.extend([tick, *v] for v in checks if v[2] < -guard.tolerance)
    return dict(counts=counts, clipped=bool(clipped), violations=violations,
                closest=closest, max_increment=float(abs(delivered).max()))


def score(rows, desired, stride, transforms):
    base = probe.response(rows['prior']['counts'], stride)
    idle = np.array(rows['idle']['counts'])
    passed = True
    for key, row in rows.items():
        error = np.abs(np.asarray(row['counts']) - idle)
        row['end_counts'] = error[-1].tolist()
        outside = np.flatnonzero(np.max(error, axis=1) > 2)
        row['settled_by'] = int(outside[-1] + 1) if len(outside) else 0
        passed &= not (row['clipped'] or row['violations'] or error[-1].max() > 2)
        if key in ('idle', 'prior'):
            continue
        start = perf_counter_ns()
        m = probe.estimate(row['counts'], stride, base)
        row['estimate_ns'] = perf_counter_ns() - start
        raw = probe.response(row['counts'], stride)
        scores = probe.compare(desired, m, raw, transforms[key])
        row.update(scores=scores, estimate=m.tolist(), raw=raw.tolist())
        rms = scores['calibrated']['rms']
        passed &= rms <= 1e-10 if key == 'ordinary' else rms < scores['unchanged']['rms']
    return bool(passed)


def run():
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    start = process_time()
    from . import unassisted as game, joint_coupling_trials as job
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt29_arm_clearance as clearance
    plan = w.G.S.C.NEAR.source.PLAN
    stand = game.cap.opening.live.base.stand
    files = {ROOT/'PROTOCOL.md', HISTORY, TAPES, plan, game.motor.BANK, Path(__file__)}
    files.update(Path(k.__file__) for k in (probe, job, stand, w, w.N, w.W, far,
                                           w.G.S.C.speed, game.cap.opening, clearance))
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}
    assert pins[str(ROOT/'PROTOCOL.md')] == '5104491ce531b8f75fcb68a694844f6dad99c26d1471099a740c27b1b618397c'
    with gzip.open(HISTORY) as f:
        point = json.load(f)['games'][0]['points'][0]
    with gzip.open(TAPES) as f:
        records = json.load(f)['rows']
    desired = np.asarray([r['issued'][1] for r in records])
    assert len({r['launch'] for r in records}) == len(records) == 40
    assert job.learner.ROLES[1] == 'frozen'
    with np.load(game.motor.BANK) as f:
        limits = f['limits'][:, :5]
    ready = game._read(plan)['ready']
    transforms = {k: job.interface(s) for k, s in
                  [('idle', 0), ('prior', 0), ('ordinary', 0), ('positive', 1), ('negative', -1)]}
    rows = {}
    with (stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a, cad), patch.object(w.N, 'S', far), w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model, 'stock')
        a.max_steps = 1000000
        guard = clearance.ArmClearance(cad.model)
        assert cad.model.geom('cl026_support').id in guard.second
        for key, transform in transforms.items():
            rows[key] = capture(a, guard, w.W.motor.MP.FAR_COMMAND, point, np.array(ready[:5]),
                                limits, transform, key == 'idle')
    passed = score(rows, desired, limits[0], transforms)
    result = dict(passed=passed, rows=rows, pins=pins, stride=limits[0].tolist(),
                  launches=[r['launch'] for r in records], cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result, sort_keys=True, allow_nan=False) + '\n')
    print('pass', passed, 'CPU seconds', result['cpu'])


if __name__ == '__main__':
    run()
