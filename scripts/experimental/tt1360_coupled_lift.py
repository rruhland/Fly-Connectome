"""Direct joint change to close the face while increasing upward blade velocity."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt653_body_feedback as body, tt1065_rotary_transfer as pose
from . import tt1310_height_readout as H, tt1303_left_windows as L
from .tt4_transfer_trial import _hash, _read, _write

P, X, U = H.P, H.X, H.U
ROOT = Path('artifacts/tt1360_coupled_lift')
PLAN = ROOT / 'protocol.json'
# Change in upward normal and in upward speed (m/s).
TARGETS = np.array([[0., 0.], [-.08, .50], [.08, -.50], [-.08, 0.],
                    [0., .50], [-.04, .25]])
AT = 8


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(m.__file__) for m in (H, X, U, P, L, body, pose, P.T, P.E)]
    files.extend([Path(__file__), pose.MODEL, P.V.C.L.F.CPP])
    for source in (P, L):
        files.extend([source.PLAN, source.DATA, source.ROOT / 'summary.json'])
        files.extend(Path(r['f']) for r in _read(source.ROOT / 'summary.json')['rows'])
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        targets=TARGETS.tolist(), method='Use TT1311 low contact findings. At +8 if onset vy '
        'below -4.25 and current vy at most -3.6 and z below .97 m, ask for a smaller '
        'upward normal and faster upward motion. TT653 closed-loop response with TT1065 '
        'local encoder tangent and a fixed damped inverse. No rollout in readout. '
        'TT1106 two passes refresh body at +10. Camera retained. Compare signed pair, '
        'single components and half size. Original actions and awards must match. '
        'Check early frame speed at last complete pre-contact encoder interval shared '
        'across signed arms and original. Use all TT1280 and TT1303 observations. '
        'TT1189, TT1251 and TT1187 for development. TT1255 as separate launch '
        'retention check after TT1311 inspection. TT1303 as separate left failures. '
        'Known historical records including original scores, no fresh claims.',
        gate='Consider live check if coupled gains at least three net on development '
        'with at most one loss, preserves TT1255, gains on TT1303 and beats reversed. '
        'Measure favorable tilt and upward velocity together on at least two thirds '
        'of paired contacts. No tuning on the two separate panels.'))


def eligible(onset, x):
    return (P.eligible(onset) and x is not None and x[4] <= -3.6 and x[2] < .97
            and -1.45 < x[1] < 0.)


class Lift:
    """Compile linear differential drive response once from earlier arm experience."""
    def __init__(self, limits, gain):
        self.arm = pose.Arm()
        a, b = body.dynamics(self.arm.motion)
        b *= limits[0][:5]
        effect = np.zeros((15, 40))
        self.response = [effect[:5]]
        for j in range(8):
            effect = (a - b @ gain) @ effect
            effect[:, 5*j:5*j+5] += b
            self.response.append(effect[:5])

    def read(self, x, q, targets=TARGETS):
        # A curved receiving plane approximates the range of observed strike depths.
        cross = x[0] + x[3] * (-1.51-x[1]) / x[4]
        depth = -1.58 + min(.14, .7*cross**2)
        h = int(np.clip(round(60 * (depth-x[1]) / x[4]), 3, 8))
        jac = self.arm.tangent(q)
        jac[3:] *= np.sign(self.arm.pose(q)[0, 4])
        at = jac @ self.response[h]
        pre = jac @ self.response[h-1]
        # Span the two intervals bracketing the last complete pre-contact sample.
        speed = 30 * jac[:3] @ (self.response[h]-self.response[h-2])
        center = (.5 * (at+pre))[[0, 1, 2, 3, 5]]
        scale = np.array([.012, .022, .010, .060, .040, .4, .5, .23])
        op = np.vstack((center, speed)) / scale[:, None]
        rhs = np.zeros((len(targets), 8))
        rhs[:, [4, 7]] = targets / scale[[4, 7]]
        drives = np.linalg.solve(op @ op.T + .45**2*np.eye(8), rhs.T).T @ op
        drives /= np.maximum(1., np.max(abs(drives), axis=1, keepdims=True)/.55)
        return h, drives.reshape(-1, 8, 5)


def evaluate(sim, c, r, drives):
    events = []
    measure = U.P.T.measure

    def logged(*args):
        z = measure(*args)
        for a, e in zip(z['approach'], z['exit'], strict=True):
            events.append(dict(contact=float(60*a[0]) if a[18] else None,
                               exit=e[2:5].tolist() if e[1] else None))
        return z

    d, hand = zip(*drives)
    with patch.object(U.P.T, 'measure', logged):
        y, trace = U.trial(sim, c.args, np.array(d), np.array(hand),
                           np.zeros((len(d), 6, 5)), r['latch'])
    return y, trace, events


def compare(sim, m, lift, r, c):
    w, tape, mem = X.initial(r)
    base = X.raw(m, mem, w, tape, 'prior')
    x = w['ticks'][AT]['x']
    if not eligible(r['onset'], x):
        y, _, e = evaluate(sim, c, r, [base])
        assert y[0] == r['paid']
        return dict(active=False, legal=y.tolist()*len(TARGETS), events=e*len(TARGETS))
    q = np.array(w['ticks'][AT]['q'])
    h, delta = lift.read(x, q)
    offset = AT-6

    def edited(change, trace=None):
        d, n = base if trace is None else X.raw(m, mem, w, tape, 'prior', trace)
        d = d.copy()
        d[offset:offset+8] += change
        return d, n

    fixed, traces, _ = evaluate(sim, c, r, [edited(ch) for ch in delta])
    y, actual, events = evaluate(sim, c, r, [edited(ch, t) for ch, t in zip(delta, traces, strict=True)])
    assert y[0] == fixed[0] == r['paid']
    np.testing.assert_allclose(actual[:, :5, 6:11], traces[:, :5, 6:11], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(actual[:, offset, 6:11], np.tile(q[:5], (len(y), 1)), atol=1e-8, rtol=0.)
    if all(e['contact'] for e in events[:3]):
        j = int(np.ceil(min(e['contact'] for e in events[:3])-1.e-7))-1
        for e, trace in zip(events[:3], actual[:3], strict=True):
            before, after = lift.arm.pose(trace[j-1:j+1, 6:11])
            e.update(tick=j+6, tilt=float(after[5]*np.sign(after[4])),
                     up=float(60*(after[2]-before[2])), center=after[:3].tolist())
    return dict(active=True, h=h, legal=y.tolist(), events=events,
                peak=float(np.max(abs(delta[1]))))


def stats(rows):
    pairs = [r['events'][:3] for r in rows if 'up' in r['events'][0]]
    effects = {}
    for key in ('up', 'tilt'):
        values = np.array([[e[key] for e in p] for p in pairs])
        effects[key] = np.median(values[:, 1:] - values[:, :1], axis=0).tolist()
    dy = [p[1]['exit'][1]-p[0]['exit'][1] for p in pairs if p[1]['exit'] and p[0]['exit']]
    both = sum(f['tilt'] < b['tilt'] and f['up'] > b['up'] for _, f, b in pairs)
    return dict(n=len(rows), active=sum(r['active'] for r in rows), pairs=len(pairs),
                signed=both, median_delta=effects, median_forward=float(np.median(dy)),
                **H.stats(rows))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == v for f, v in p['pins'].items())
    t = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    lift = Lift(m.limits, m.actor.gain)
    records = []
    with P.T.course(a), P.S.C.NEAR.local.partner.enabled([]):
        for source in (P, L):
            for i, (r, c) in enumerate(source.load(m)):
                c.restore(a)
                outcome = compare(sim, m, lift, r, c)
                group = {1255:'retention', 1301:'left'}.get(r['panel'], 'development')
                records.append(dict(index=i, launch=r['launch'], panel=r['panel'], group=group,
                                    source=r['source'], **outcome))
    report = {k:stats([r for r in records if r['group'] == k]) for k in ('development', 'retention', 'left')}
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), records=records,
           stats=report, cpu=process_time()-t))
    print(report, process_time()-t)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
