"""A phase-aligned left stroke learned from repeated practice, with live encoder feedback."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1303_left_windows as left, tt1106_causal_preparation as scorer
from . import tt1132_practice_axes as optics
from .tt4_transfer_trial import _hash, _read, _write

old = left.replay
ROOT = Path('artifacts/tt1330_left_motion')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'motion.json'
HISTORY = ROOT/'history.json.gz'
STEPS = 12
TRAIN = 7
ROUNDS = 19
SEED = 13301212
MODES = ['prior', 'motion', 'initial', 'fixed', 'rotated', 'no_guard']


def cue(x):
    if x is None or x[4] >= -.85 or x[1] <= -1.2:
        return None
    return optics.views(np.array(x)[None])[0] * optics.CUT


def eligible(onset, sight, protect=True):
    if sight is None or not old.eligible(onset):
        return False
    time, x, z, _, _, vz = sight
    return bool(4. <= time <= 10. and -.4 <= x <= -.2 and .92 <= z <= 1.10 and
                (not protect or vz >= .20))


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(m.__file__) for m in (left, old, scorer, optics, left.cache, left.V, left.E)]
    files += [Path(__file__), left.PLAN, left.DATA, left.ROOT/'summary.json',
              old.PLAN, old.DATA, old.ROOT/'summary.json']
    train, other = [_read(t.ROOT/'summary.json')['rows'] for t in (left, old)]
    assert len(train) == 11 and len(other) == 44
    assert len({r['launch'] for r in train}) == 11
    assert not {r['launch'] for r in train} & {r['launch'] for r in other}
    assert all(eligible(r['onset'], cue(r['x'])) for r in train[:TRAIN])
    _write(PLAN, dict(pins={str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files},
        train=[r['launch'] for r in train[:TRAIN]], seed=SEED, modes=MODES,
        method='Fit a new 12-command closed-loop movement at control six. Use only the '
        'first seven TT1303 examples. Align their earlier unsuccessful drive sequences '
        'to the projected time to y=-1.53. Estimate lateral dependence by ridge. '
        'Use 19 populations of signed perturbations to train shared drive offsets, '
        'slope and sensitivities to optical time, lateral position and height on the '
        'seven training launches together. Shaped practice feedback uses legal '
        'return, contact and separation velocity. No simulation or selection over '
        'actions at deployment. TT1106 with encoder feedback and rate clipping. '
        'Test the remaining four TT1303 and all forty-four TT1280 cuts. Observed '
        'historical outcomes and optical cues before choosing support. Require '
        'fast approaches, projected 4 to 10 controls, x from -.40 to -.20, '
        'height .92 to 1.10, rising >=.20 m/s. Report the same motion without '
        'the last protection as a stress test. Additional controls are no reward '
        'learning, fixed at training mean sight, and rotated cues per split.',
        gate='Require >=4/7 training wins, >=1 other TT1303 win and >=2 added '
        'TT1280 wins, no spoil and a higher combined held count than initial, '
        'fixed or rotated before a larger pilot. Historical strokes only.'))


def check():
    assert all(_hash(Path(f)) == h for f, h in _read(PLAN)['pins'].items())


def aligned(d, delta):
    """Sample the shared drive in controls relative to the predicted crossing."""
    t = np.arange(STEPS)
    return np.column_stack([np.interp(t+delta, t, v) for v in d.T])


def start(m, examples):
    views = np.array([cue(r['x']) for r, _ in examples])
    anchor = views.mean(axis=0)
    x = (views[:, 1] - anchor[1]) / .055
    y = []
    for (r, _), v in zip(examples, views, strict=True):
        pt = _read(Path(r['f']))['points'][r['j']]
        d, _ = left.cache.H.original(m, pt, r['k'])
        y.append(aligned(d[:STEPS], v[0]-anchor[0]))
    y = np.stack(y)
    slope = np.einsum('i,ijk->jk', x, y)/(1. + x@x)
    return dict(anchor=anchor.tolist(), mean=y.mean(axis=0).tolist(), slope=slope.tolist())


def basis(params, sight):
    center = np.asarray(params['anchor'])
    dt, side, high = np.clip((sight[:3] - center[:3])/[1.5, .055, .04], -1.8, 1.8)
    base = np.asarray(params['mean']) + side*np.asarray(params['slope'])
    drive = aligned(base, -1.5 * dt)
    phase = np.clip((np.arange(STEPS)-sight[0]+3.)/4., -1., 1.)
    x = np.broadcast_to([1., 0., side, dt, high], (STEPS, 5)).copy()
    x[:, 1] = phase
    return drive, x


def readout(params, sight):
    base, features = basis(params, sight)
    return base + features @ np.asarray(params['weights'])


def practice(sim, cut, latch, drives):
    """Private training scorer. TT1106 implements clipping and holds after expiry."""
    n = len(drives)
    full = np.zeros((n, 32, 5))
    full[:, :STEPS] = drives
    logged = []
    measure = left.E.measure

    def record(*args):
        res = measure(*args)
        logged.append(res['exit'])
        return res

    with patch.object(left.E, 'measure', record):
        ok, _ = scorer.trial(sim, cut.args, full, np.full(n, STEPS), np.zeros((n, 6, 5)), latch)
    feedback, = logged
    goal = (np.array([0., .685, .78]) - feedback[:, 5:8]) / .61
    goal[:, 2] += .5 * 9.81 * .61
    miss = np.linalg.norm(feedback[:, 2:5]-goal, axis=1)
    loss = (~ok).astype(float) + np.where(feedback[:, 1] > 0, .10 * np.minimum(6., miss), .80)
    assert np.all(np.isfinite(loss))
    return ok, loss, feedback


def train(a, sim, examples, initial):
    rng = np.random.default_rng(SEED)
    transforms = [basis(initial, cue(r['x'])) for r, _ in examples]
    center = np.zeros(25)
    scale = np.repeat([.36, .27, .19, .16, .15], 5)
    cov = np.eye(25)
    elite = center[None]
    history = []
    for step in range(ROUNDS):
        delta = rng.normal(size=(15, 25)) @ np.linalg.cholesky(cov).T
        pool = np.vstack([elite, center + delta, center - delta])
        matrices = (pool * scale).reshape(-1, 5, 5)
        ok, losses = [], []
        for (r, c), (d, x) in zip(examples, transforms, strict=True):
            c.restore(a)
            legal, error, _ = practice(sim, c, r['latch'], d + x @ matrices)
            ok.append(legal)
            losses.append(error)
        cost = np.mean(losses, axis=0) + .005 * np.mean(pool**2, axis=1)
        order = np.argsort(cost, kind='stable')[:7]
        elite = pool[order]
        history.append(dict(matrices=matrices.tolist(), legal=np.asarray(ok).tolist(),
                            cost=cost.tolist(), best=int(order[0])))
        print(step, np.sum(ok, axis=0)[order[0]], round(float(cost[order[0]]), 3),
              round(process_time(), 1), flush=True)
        center = elite.mean(axis=0)
        cov = .52 * cov + .48 * np.cov(elite.T) + .02 * np.eye(25)
    return dict(initial, weights=history[-1]['matrices'][history[-1]['best']]), history


def stats(records):
    y = np.array([r['legal'] for r in records])
    return dict(n=len(records), active=sum(r['active'] for r in records),
                legal=y.sum(axis=0).tolist(), saved=(y & ~y[:, :1]).sum(axis=0).tolist(),
                lost=(~y & y[:, :1]).sum(axis=0).tolist())


def test_split(a, sim, group, cases, params):
    sights = [cue(r['x']) for r, _ in cases]
    active = [eligible(r['onset'], s) for (r, _), s in zip(cases, sights, strict=True)]
    indices = np.flatnonzero(active).tolist()
    shuffle = dict(zip(indices, indices[1:]+indices[:1], strict=True))
    records = []
    for i, (r, c) in enumerate(cases):
        y = [r['paid']] * len(MODES)
        probed = eligible(r['onset'], sights[i], False)
        extras = {}
        if probed:
            drives = np.stack([readout(params, sights[i]), basis(params, sights[i])[0],
                               readout(params, np.array(params['anchor'])),
                               readout(params, sights[shuffle.get(i, i)])])
            c.restore(a)
            legal, _, out = practice(sim, c, r['latch'], drives)
            y[-1] = bool(legal[0])
            if active[i]:
                y[1:-1] = legal.tolist()
            extras = dict(transfer=shuffle.get(i), separated=bool(out[0, 1]),
                          velocity=out[0, 2:5].tolist() if out[0, 1] else None)
        records.append(dict(group=group, i=i, panel=r['panel'], launch=r['launch'], leg=r['k'],
                            active=active[i], probed=probed, legal=y, **extras))
    return records


def run():
    check()
    left.S.C.worker([3])
    a = left.S.M.WORLD[0][0]
    sim = left.cache._env(a).engine.predict
    m = left.T.motor('prior')
    data, other = list(left.load(m)), list(old.load(m))
    groups = dict(train=data[:TRAIN], held=data[TRAIN:], transfer=other)
    with left.T.course(a), left.S.C.NEAR.local.partner.enabled([]):
        if not MODEL.exists():
            init = start(m, groups['train'])
            policy, history = train(a, sim, groups['train'], init)
            _write(HISTORY, history)
            _write(MODEL, dict(protocol=_hash(PLAN), history=_hash(HISTORY), params=policy))
        record = _read(MODEL)
        assert record['protocol'] == _hash(PLAN) and record['history'] == _hash(HISTORY)
        results = {k:test_split(a, sim, k, group, record['params']) for k, group in groups.items()}
    report = {k:stats(rows) for k, rows in results.items()}
    t, h, v = [np.array(report[k]['legal']) for k in groups]
    advance = (t[1] >= 4 and h[1] >= 1 and v[1] >= v[0]+2 and report['transfer']['lost'][1] == 0
               and (h+v)[1] > max((h+v)[2:5]))
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), model=_hash(MODEL), records=results,
                                    stats=report, advance=bool(advance), cpu=process_time()))
    print(report, bool(advance))


if __name__ == '__main__':
    for action in sys.argv[1:]:
        globals()[action]()
