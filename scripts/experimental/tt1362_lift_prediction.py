"""Test a frozen nonlinear motor fit on the same bounded reference changes."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1361_lift_audit as A, tt691_scheduled_tracking as motor
from .tt4_transfer_trial import _hash, _read, _write

P, X, test = A.P, A.X, A.test
ROOT = Path('artifacts/tt1362_lift_prediction')


def measure(arm, trace, end, model):
    # Use the actual joint reference increments and first encoder reading.
    # This is offline system identification, with the response time supplied.
    a, b = A.body.dynamics(arm.motion)
    start = np.array([A.body.body(t[2, 6:11], t[1, 6:11], t[1, 11:16]) for t in trace])
    np.testing.assert_allclose(start[0], start[1], atol=1e-9, rtol=0.)
    nonlinear = [start]
    linear = [np.zeros(15)]
    for i in range(2, end):
        u = trace[:, i, 11:16]-trace[:, i-1, 11:16]
        nonlinear.append(motor.H.step(nonlinear[-1], u, model))
        linear.append(a@linear[-1]+b@(u[1]-u[0]))
    actual = trace[:, end-1:end+1, 6:11]
    nonlinear = np.stack(nonlinear[-2:], axis=1)[:, :, :5]
    linear = np.array(linear[-2:])[:, :5]

    def contrast(q):
        dp = arm.pose(q[1])-arm.pose(q[0])
        return [float(60*(dp[1, 2]-dp[0, 2])), float(dp[1, 5]*np.sign(arm.pose(q[0])[1, 4]))]

    # Give both differential estimates the identical original posture as origin.
    def at(diff):
        return contrast(np.stack((actual[0], actual[0]+diff)))
    return dict(actual=contrast(actual), linear=at(linear),
                local=at(nonlinear[1]-nonlinear[0]))


def run(slot):
    t = process_time()
    assert _read(A.SRC)['protocol'] == _hash(test.PLAN)
    assert all(_hash(Path(k)) == h for k, h in _read(test.PLAN)['pins'].items())
    assert _hash(motor.MODEL) == _read(motor.ROOT/'fit.json')['model']
    rows = _read(A.SRC)['records']
    with np.load(motor.MODEL) as f:
        model = f['a'], f['b'], f['readout']
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    lift = test.Lift(m.limits, m.actor.gain)
    data = []
    with P.T.course(a), P.S.C.NEAR.local.partner.enabled([]):
        for i, (r, c) in enumerate(P.load(m)):
            obs = rows[i]
            if obs['group'] != 'development' or 'up' not in obs['events'][0]:
                continue
            c.restore(a)
            w, tape, mem = X.initial(r)
            tick = w['ticks'][8]
            _, delta = lift.read(tick['x'], np.asarray(tick['q']))
            j = obs['events'][0]['tick']-6

            def drive(k, trace=None):
                d, n = X.raw(m, mem, w, tape, 'prior', trace)
                d[2:10] += delta[k]
                return d, n

            _, h, _ = test.evaluate(sim, c, r, [drive(k) for k in (0, 1)])
            y, trace, _ = test.evaluate(sim, c, r, [drive(k, h[k]) for k in (0, 1)])
            assert y.tolist() == obs['legal'][:2]
            result = measure(lift.arm, trace, j, model)
            for p, key in enumerate(('up', 'tilt')):
                np.testing.assert_allclose(result['actual'][p],
                    obs['events'][1][key]-obs['events'][0][key], atol=1e-9)
            data.append(dict(index=i, **result))
    stats = {}
    truth = np.array([r['actual'] for r in data])
    for label in ('zero', 'linear', 'local'):
        estimate = np.array([r[label] for r in data]) if label != 'zero' else np.zeros_like(truth)
        error = estimate - truth
        stats[label] = dict(mae=np.mean(abs(error), axis=0).tolist(),
                            rms=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                            bias=error.mean(0).tolist())
    ROOT.mkdir(exist_ok=True)
    pins = [Path(__file__), Path(motor.H.__file__), motor.MODEL, A.SRC, test.PLAN]
    _write(ROOT/'summary.json', dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
           for f in pins}, records=data, stats=stats, cpu=process_time()-t))
    print(stats)


if __name__ == '__main__':
    run(sys.argv[1])
