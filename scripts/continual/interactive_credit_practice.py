"""CL1493. Offline practice under weaker rebound on CL908's original keys."""
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch

import numpy as np

from . import free_intercept as fit, queued_motion_trials as prior

ROOT = Path('artifacts/cl1493_interactive_credit')
PLAN = ROOT/'PROTOCOL.md'
COORDS = ROOT/'alternative.npz'
LOG = ROOT/'practice.json'
RATIO = 1.527


def residual(z, arm, shift, initial, cap, f, limits, ratio=RATIO):
    """CL907 practice objective with a configurable normal impulse ratio."""
    x, incoming, outgoing = fit.target(f, z)
    t, q, u, v = fit.endpoints(z, initial, cap, f[2]*60.)
    pose, ahead = np.split(arm.pose(np.vstack([q, q+.01*v])), 2)
    speed = (ahead-pose)*6000.
    gap = x - pose[:, :3] - shift
    n = -pose[:, 3:]
    depth = (gap*n).sum(1, keepdims=True)
    tangential = gap-depth*n
    drive = (n*speed[:, :3]+gap*speed[:, 3:]).sum(1, keepdims=True)
    bounce = .9*incoming + n*(ratio*drive-(ratio-.1)*(incoming*n).sum(1, keepdims=True))
    lo, hi = limits[1:, :5]
    start = initial + (t-6.5)*u
    poses = np.column_stack([start, q+v])
    violation = poses - np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
    return np.column_stack([(depth-.026)/.003, tangential/.037, (bounce-outgoing)/.37,
                            violation/.006, .23*z, .42*(v-u)/cap])


def pins(files):
    return {str(p.resolve().relative_to(Path.cwd())):prior.digest(p) for p in sorted(files)}


def run():
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    from . import intercept_memory_trials as study
    from scripts.experimental import tt1065_rotary_transfer as body
    assert prior.digest(PLAN) == '57add1528d94c53e29676e45ad0598f31dab75383522ebd29a71e17456beff1a'
    src = study.practice
    files = {PLAN, Path(__file__), body.MODEL, study.engine.forecast.optics.gap.DATA,
             ROOT.parent/'cl882_impact_recall/README.md'}
    files.update(Path(m.__file__) for m in (body, fit, study, src, study.engine, prior))
    assert not COORDS.exists() and not LOG.exists()
    bank, excluded, _ = study.training(files)
    ids, pairs = src.examples(files)
    assert set(ids) == excluded and len(pairs) == 277
    cap = fit.speeds(src.load(fit.PRACTICE, files)['games'])
    arm, shift = body.Arm(), study.engine.load_shift()
    limits = study.engine.motor.Motor(False).limits[:, :5]
    examples = []
    # The original solver is confined to offline demonstrations.
    with patch.object(fit, 'residual', residual):
        for slot in range(4):
            for i in range(slot, len(pairs), 4):
                if prior.cpu() >= 280:
                    raise RuntimeError('Incomplete practice')
                f, initial = pairs[i]
                for key in src.variants(i, f):
                    np.testing.assert_array_equal(key, bank[0][len(examples)])
                    z, cost = fit.solve(arm, shift, initial, cap, key, limits)
                    clock = 60*key[2]
                    t, q, _, v = fit.endpoints(z[None], initial, cap, clock)
                    examples.append((np.r_[q[0]-initial, v[0], t[0, 0]-clock], cost))
            print(slot, len(examples), round(prior.cpu(), 2), flush=True)
    assert len(examples) == len(bank[0]) == 2216
    codes, costs = map(np.array, zip(*examples, strict=True))
    assert np.isfinite(codes).all() and np.isfinite(costs).all()
    with COORDS.open('xb') as f:
        np.savez_compressed(f, coordinates=codes, cost=costs)
    files.add(COORDS)
    doc = dict(ratio=RATIO, count=len(examples), speed=cap.tolist(), pins=pins(files), cpu=prior.cpu())
    with LOG.open('x') as f:
        json.dump(doc, f, allow_nan=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    run()
