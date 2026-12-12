"""Account for the vertical velocity and angle actually achieved by TT1360."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt1360_coupled_lift as test
from .tt4_transfer_trial import _hash, _read, _write

P, X, body = test.P, test.X, test.body
ROOT = Path('artifacts/tt1361_lift_audit')
SRC = test.ROOT / 'summary.json'
PARTS = ('linear', 'finish', 'rate', 'range', 'dynamics', 'geometry')


def breakdown(m, lift, trace, d, delta, end):
    """Resolve the actual change into additive terms under the TT653 local model."""
    a, b = body.dynamics(lift.arm.motion)
    stride, low, high = (np.array(x[:5]) for x in m.limits)
    b *= stride
    gain = m.actor.gain
    state = np.zeros((5, 15))
    effects = []
    count = np.zeros(5)
    for i in range(2, end+1):
        q, prev, ref = trace[:, i, 6:11], trace[:, i-1, 6:11], trace[:, i-1, 11:16]
        s = np.array([body.body(*args) for args in zip(q, prev, ref, strict=True)])
        current = s[1]-s[0]
        np.testing.assert_allclose(state.sum(0), current, atol=1e-9, rtol=0.)
        jac = lift.arm.tangent(q[0])
        poses = lift.arm.pose(q)
        signs = np.sign(poses[:, 4])
        assert signs[0] == signs[1]
        jac[3:] *= signs[0]
        poses[:, 3:] *= signs[:, None]
        parts = state[:, :5] @ jac.T
        effects.append(np.vstack((parts, poses[1]-poses[0]-parts.sum(0))))
        if i == end:
            break
        rate = d[:, i] - s @ gain.T
        u = np.clip(rate, -.8, .8)
        count += abs(u[0]) >= .799999
        achieved = trace[:, i, 11:16]
        np.testing.assert_allclose(achieved, np.clip(ref+stride*u, low, high), atol=1e-9, rtol=0.)
        bounded = (achieved-ref)/stride
        after = trace[:, i+1, 6:11]
        next_s = np.array([body.body(*args) for args in zip(after, q, achieved, strict=True)])
        edit = delta[i-2]
        inputs = np.stack([edit, d[1, i]-d[0, i]-edit, np.diff(u-rate, axis=0)[0],
                           np.diff(bounded-u, axis=0)[0]])
        state = state @ (a-b@gain).T
        state[:4] += inputs @ b.T
        state[4] += next_s[1]-next_s[0] - a@current - b@(bounded[1]-bounded[0])
    return np.stack([60*(effects[-1][:, 2]-effects[-2][:, 2]), effects[-1][:, 5]]), count


def audit(sim, m, lift, r, c, obs):
    w, tape, mem = X.initial(r)
    x, q = w['ticks'][8]['x'], np.array(w['ticks'][8]['q'])
    h, delta = lift.read(x, q)
    expected = obs['events']
    j = expected[0]['tick']-6
    assert obs['h'] == h

    def drives(row, trace=None):
        d, n = X.raw(m, mem, w, tape, 'prior', trace)
        d[2:10] += delta[row]
        assert n >= j
        return d, n

    _, first, _ = test.evaluate(sim, c, r, [drives(k) for k in (0, 1)])
    inputs = [drives(k, first[k]) for k in (0, 1)]
    y, trace, events = test.evaluate(sim, c, r, inputs)
    assert y.tolist() == obs['legal'][:2]
    d = np.stack([z[0] for z in inputs])
    labels, count = breakdown(m, lift, trace, d, delta[1], j)
    for k, key in enumerate(('up', 'tilt')):
        np.testing.assert_allclose(labels[k].sum(), expected[1][key]-expected[0][key], atol=1e-8)
    jac = lift.arm.tangent(q)
    req = delta[1].ravel()
    v = float(30*jac[2] @ (lift.response[h]-lift.response[h-2]) @ req)
    return dict(index=obs['index'], controls=j-2, saturated=count.tolist(), h=h,
                predicted_mean_up=v, up=labels[0].tolist(), tilt=labels[1].tolist())


def run(slot):
    t = process_time()
    assert _read(SRC)['protocol'] == _hash(test.PLAN)
    assert all(_hash(Path(k)) == h for k, h in _read(test.PLAN)['pins'].items())
    rows = _read(SRC)['records']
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
            data.append(audit(sim, m, lift, r, c, obs))
    stats = dict(controls=sum(r['controls'] for r in data),
                 saturated=np.sum([r['saturated'] for r in data], axis=0).tolist(),
                 predicted_mean_up=float(np.mean([r['predicted_mean_up'] for r in data])))
    for key in ('up', 'tilt'):
        values = np.array([r[key] for r in data])
        stats[key] = dict(mean=values.mean(0).tolist(), median=np.median(values, axis=0).tolist(),
                          total=float(values.sum(1).mean()))
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json', dict(script=_hash(Path(__file__)), source=_hash(SRC),
           records=data, stats=stats, parts=PARTS, cpu=process_time()-t))
    print(stats)


if __name__ == '__main__':
    run(sys.argv[1])
