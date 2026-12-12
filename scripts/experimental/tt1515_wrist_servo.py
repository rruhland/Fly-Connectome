"""Counter-rotate the racket as the proximal joints move during a fast block."""
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.stats import qmc

from . import tt1473_unified_wings as C, tt1065_rotary_transfer as R, tt1155_practice_archive as H
from .tt4_transfer_trial import _hash, _read, _write

P, D = C.P, C.D
ROOT = Path('artifacts/tt1515_wrist_servo')
PLAN = ROOT / 'protocol.json'
ROLES = ['prior', 'target', 'servo', 'servo_disabled', 'target_plus_servo']


def program(x, limits, coef, params, feedback=True):
    """Translate the onset camera packet into an affine joint feedback law."""
    stride, low, high = limits[:, :5]
    dt = (-1.53-x[1])/x[4]
    side = x[0]+dt*x[3]
    direction = 1. if side < 0 else -1.
    pan = np.arctan2(direction*np.clip(abs(side), .15, .45), 1.53+coef[1, 0])
    tilt, lead, trim, speed = np.atleast_2d(params).T
    phi = np.radians(tilt)
    bend = np.pi-np.arctan2(np.cos(pan)*np.cos(phi), np.sin(phi))
    roll = np.arccos(np.sin(pan)*np.cos(phi))-np.arctan2(*coef[-2:, 1][::-1])
    target = np.broadcast_to(low, (len(phi), 32, 5)).copy()
    target[:, :, 0] = (pan+direction*lead)[:, None]
    target[:, :, 4] = (roll+direction*trim)[:, None]
    phase = np.clip(np.arange(32)+3-60*dt, -5., 4.)
    target[:, :, 3] = (-bend-sum(low[1:3]))[:, None] + speed[:, None]*phase
    # Roll cancels pan and bend cancels the shoulder and elbow. Use two ticks
    # of measured angular motion as lead while the wrist is catching up.
    cross = np.zeros((5, 5))
    if feedback:
        cross[3, 1:3] = .8
        cross[4, 0] = .7
    nominal = np.r_[pan, low[1:3], 0., 0.]
    gain = np.column_stack([np.eye(5)+cross, 2*cross, np.eye(5)])/stride[:, None]
    return (np.clip(target, low, high)+cross@nominal)/stride, gain


def action(drive, gain, q, prev, ref):
    q = np.asarray(q[:5])
    state = np.r_[q, q-prev[:5], ref[:5]-q]
    return np.r_[np.clip(drive-gain@state, -.8, .8), 0.]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    samples = qmc.Sobol(4, scramble=True, seed=15151212).random_base2(5)
    params = qmc.scale(samples, [10., -.10, -.12, -.025], [34., .22, .22, .040])
    files = [Path(m.__file__) for m in (C, D, R, H, P, P.E, P.V, P.V.J, P.E.C.L.F)]
    files += [Path(__file__), C.PLAN, C.DATA, C.ROOT/'summary.json', R.MODEL, P.E.C.L.F.CPP]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        params=params.tolist(), roles=ROLES,
        method='TT1386 geometry with one optical estimate at onset. Compensate wrist '
        'bend and roll for actual proximal joint displacement plus twice the last '
        'encoder increment. All 72 TT1473 native cuts. Fit four shared parameters '
        'separately with and without compensation by maximum total awards on other '
        'launch IDs and other release hashes, breaking ties by contact then index. '
        'Swap compensation at fixed parameters for both selections. No stored strokes.',
        gate='Seek at least four net gains for servo versus prior, at most four '
        'prior wins lost and more returns than target and servo_disabled.'))


def choose(rows, held):
    train = [r for r in rows if r['launch'] != held['launch'] and r['release'] != held['release']]
    y, hit = [np.array([r[k] for r in train]) for k in ('legal', 'hit')]
    return ((y+.001*hit).sum(0)).argmax(axis=1).tolist()


def evaluate(rows):
    for r in rows:
        a, b = choose(rows, r)
        r['choices'] = [a, b]
        for key in ('legal', 'hit'):
            v, w = r[key]
            r['chosen_'+key] = [r['prior_'+key], v[a], w[b], v[b], w[a]]
    def counts(rr):
        y, h = [np.array([r['chosen_'+k] for r in rr]) for k in ('legal', 'hit')]
        return dict(n=len(rr), legal=y.sum(0).tolist(), hit=h.sum(0).tolist(),
                    saved=(y & ~y[:, :1]).sum(0).tolist(), lost=(~y & y[:, :1]).sum(0).tolist())
    s = counts(rows)
    prior, target, servo, disabled, _ = s['legal']
    s['passed'] = servo >= prior+4 and s['lost'][2] <= 4 and servo > max(target, disabled)
    for wing in ('left', 'right'):
        s[wing] = counts([r for r in rows if r['family'] == wing])
    return s


def run():
    start = process_time()
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for plan in (p, _read(C.PLAN)) for f, h in plan['pins'].items())
    P.S.C.worker([2])
    a = P.S.M.WORLD[0][0]
    m, sim = P.T.motor('prior'), P.cache._env(a).engine.predict
    coef, rows = R.Arm().coef, []
    with P.T.course(a), P.S.C.NEAR.local.partner.enabled([]):
        for item in C.load(m):
            r, pt, w, cut, latch = item
            C.check(a, sim, *item)
            row = dict(prefix=r['prefix'], family=r['family'], launch=r['launch'],
                       release=H.finger(pt['shot']), prior_legal=r['paid'], legal=[], hit=[],
                       prior_hit=bool(pt['placements']['delivered'][r['k']]['near_contact']))
            tick = w['ticks'][0]
            for feedback in (False, True):
                drives, gain = program(tick['x'], m.limits, coef, p['params'], feedback)
                cut.restore(a)
                with P.V.referee(latch):
                    z = P.E.measure(sim, (gain, *cut.args[1:]), drives)
                row['legal'].append(z['legal'].tolist())
                row['hit'].append((z['approach'][:, 18] > 0).tolist())
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), round(process_time()-start, 2), flush=True)
    s = evaluate(rows)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), cpu=process_time()-start, rows=rows, stats=s))
    print(s)


if __name__ == '__main__':
    if 'design' in sys.argv:
        design()
    if 'run' in sys.argv:
        run()
