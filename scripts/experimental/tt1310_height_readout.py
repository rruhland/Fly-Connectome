"""Intervene on perceived height during a fast return, preserving later camera updates."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1282_fast_consensus as X
from .tt4_transfer_trial import _hash, _read, _write

P, U = X.P, X.U
ROOT = Path('artifacts/tt1310_height_readout')
PLAN = ROOT / 'protocol.json'
# Height in metres and first and last changed public frames, inclusive.
MODES = ((0., 6, 10), (.03, 6, 10), (-.03, 6, 10), (.015, 6, 10), (.03, 6, 9), (.03, 10, 10))


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), P.PLAN, P.DATA, P.ROOT / 'summary.json']
    files.extend(Path(m.__file__) for m in (X, U, P, P.T, P.E))
    _write(PLAN, dict(modes=MODES,
        pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        method='TT1280 fast continuing shots. After inspection of public and physical '
        'histories, target public height below .94 m at +6. Shift only the height '
        'input to the ordinary movement on current inbound frames +6 through +10. '
        'Keep camera history otherwise intact, recompute body-sensitive finish '
        'with TT1106. Check original command and award parity. Compare +30 mm '
        'to reversed and half shifts and split early vs final observations. '
        'Preserve untouched shots. Training referee alone reads separation.',
        gate='Consider live replay if +30 mm saves at least three net, loses at '
        'most one, beats reversed and has positive net on at least two panels. '
        'Panels can share launches. Exploratory only.'))


def active(x):
    return x is not None and x[2] < .94 and x[4] < -.85


def shifted(w, mode):
    dz, first, last = mode
    ticks = w['ticks'].copy()
    for j in range(first, last + 1):
        x = ticks[j]['x']
        if x is not None and x[4] < -.85:
            ticks[j] = dict(ticks[j], x=[*x[:2], x[2] + dz, *x[3:]])
    return dict(w, ticks=ticks)


def evaluate(sim, c, latch, drives):
    d, hand = zip(*drives)
    out = []
    measure = U.P.T.measure

    def record(*args):
        result = measure(*args)
        out.extend(v[2:5].tolist() if v[1] else None for v in result['exit'])
        return result

    with patch.object(U.P.T, 'measure', record):
        y, history = U.trial(sim, c.args, np.array(d), np.array(hand),
                             np.zeros((len(d), 6, 5)), latch)
    return y, history, out


def compare(sim, m, r, c):
    w, tape, mem = X.initial(r)
    assert w['ticks'][6]['x'] == r['x']
    modes = MODES if active(r['x']) else MODES[:1]
    # The ordinary pass checks archived actions and supplies the first body trace.
    base = X.raw(m, mem, w, tape, 'prior')
    y0, h0, v0 = evaluate(sim, c, r['latch'], [base])
    assert y0[0] == r['paid']
    if len(modes) == 1:
        return [r['paid']] * len(MODES), v0 * len(MODES)
    windows = [shifted(w, mode) for mode in modes]

    def score(traces):
        return evaluate(sim, c, r['latch'],
            [X.raw(m, mem, z, tape, 'prior', trace)
             for z, trace in zip(windows, traces, strict=True)])

    fixed, trace, _ = score([h0[0]] * len(modes))
    y, actual, exit_velocity = score(trace)
    assert fixed[0] == y[0] == y0[0]
    np.testing.assert_allclose(actual[:, :5, 6:11], trace[:, :5, 6:11], atol=1e-8, rtol=0.)
    return y.tolist(), exit_velocity


def stats(records):
    y = np.array([row['legal'] for row in records], bool)
    return dict(legal=y.sum(0).tolist(), saved=(~y[:, :1] & y).sum(0).tolist(),
                lost=(y[:, :1] & ~y).sum(0).tolist(), upper=int(y.any(1).sum()))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == v for f, v in p['pins'].items())
    assert p['modes'] == list(map(list, MODES))
    t = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    records = []
    with P.T.course(a), P.S.C.NEAR.local.partner.enabled([]):
        for i, (r, c) in enumerate(P.load(m)):
            c.restore(a)
            y, v = compare(sim, m, r, c)
            records.append(dict(index=i, launch=r['launch'], panel=r['panel'],
                                active=active(r['x']), legal=y, velocity=v))
    panels = {k: stats([r for r in records if r['panel'] == k]) for k in P.PANELS}
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), records=records,
           stats=stats(records), panels=panels, cpu=process_time()-t))
    print(stats(records), panels, process_time()-t)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
