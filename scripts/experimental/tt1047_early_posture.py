"""Position and velocity targets for the first six controls only."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from . import tt1037_practice_cuts as P, tt1036_bounded_teacher as A
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1047_early_posture')
PLAN = ROOT/'protocol.json'
K, Body, H = A.K, A.Body, P.H
N = 6
DIRECT = ('position', 'position_velocity', 'full_state')
SIGNED = tuple(f'{target}_{axis}_{side}' for target in ('angle', 'rate')
               for axis in range(5) for side in ('plus', 'minus'))
BODY_SCALE = np.repeat([.28, .065, .18], 5)
TOLERANCE = np.repeat([.035, .013, .07], 5)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), Path(P.__file__), Path(A.__file__), Path(P.T.__file__),
             Path(Body.__file__), Path(K.H.__file__), Path(H.U.H.__file__),
             Path(H.U.Y.__file__), P.PLAN, P.OBS, P.REF, P.ROOT/'summary.json',
             P.F.TRAIN, P.F.ROOT/'summary.json', A.B.V.P.RESPONSE, K.S.MODEL]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        direct=DIRECT, signed=SIGNED, n=N,
        method='Use TT1037 onset fixtures for all 45 TT957 historical +6 novelties. '
        'This retrospective subset is unavailable to the controller. From only the '
        'onset image, current and previous encoder readings and reference, learn '
        'the state at +6 from prior TT1005 wins outside the test launches. Change '
        'the first six drives toward a desired posture and velocity with a bounded '
        'linear inverse around a single ordinary onset forecast. Compare targeting '
        'position only and adding reference lag. Also try signed changes of .10 rad '
        'or .030 rad/control for each joint, for leverage only. Restore unchanged '
        'recorded drive from +6 with encoder feedback throughout. No online score.',
        gate='Require 45/45 anchor agreement. Advance position and velocity to '
        'transfer if >=3 net wins and <=2 losses. Check if at least 7/17 misses '
        'can be saved by any of the twenty signed goals before learning a selector. '
        'If less, check whether feedback erases the commanded change. No tuning.'))


def key(x, body):
    cue = H.U.H.view(x) / H.U.R.SCALE[:6]
    return np.r_[cue, body/BODY_SCALE]


class Bank:
    """Targets from earlier public movements. All held launches are removed."""
    def __init__(self, held):
        with np.load(P.F.TRAIN) as f:
            mask = ~np.isin(f['launch'], list(held))
            rows = f['rows'][mask]
            assert not set(f['launch'][mask]).intersection(held)
            assert (f['n'][mask] > N).all()
        self.keys = np.stack([key(r[0, :6], r[0, 6:21]) for r in rows])
        self.tree = cKDTree(self.keys)
        self.goal = rows[:, N, 6:21].copy()
        self.goal[:, :5] -= rows[:, 0, 6:11]

    def predict(self, x, body):
        query = key(x, body)
        dist, idx = self.tree.query(query, k=64)
        z = np.c_[np.ones(len(idx)), self.keys[idx]-query]
        lhs = z.T * np.exp(-.5*(dist**2-dist[0]**2)/4.)
        penalty = np.eye(z.shape[1])
        penalty[0, 0] = 0.
        target = np.linalg.solve(lhs@z+penalty, lhs@self.goal[idx])[0]
        target[:5] += body[:5]
        return target


class Preparation:
    def __init__(self, bank):
        self.bank = bank
        self.m = H.U.Y.motor('early')
        gain, stride = self.m.actor.gain, self.m.limits[0]
        with np.load(A.B.V.P.RESPONSE) as f:
            op, self.change = A.operators(N, gain, stride, f['w'])
        self.op = np.vstack((op[-1], op[-1]-op[-2], np.tile(np.diag(stride[:5]), N)-op[-1]))

    def base(self, x, body):
        # One prior motion anchors the local rate response. No trial alternatives.
        self.m.policy.active = False
        d = self.m.policy.read(0, x)[0]
        state = body[None]
        stride, lo, hi = self.m.limits[:, :5]
        rates = []
        for u in d[:N]:
            r = state[0, :5]+state[0, 10:]
            raw = np.clip(u-self.m.actor.gain@state[0], -.8, .8)
            dr = np.clip(r+stride*raw, lo, hi)-r
            rates.append(dr/stride)
            state = K.H.step(state, dr[None], self.m.motor)
        return state[0], np.asarray(rates).ravel()

    def edit(self, delta, rates):
        n = len(delta)
        lhs = np.vstack((self.op[:n]/TOLERANCE[:n, None], .7*np.eye(5*N)))
        rhs = np.r_[delta/TOLERANCE[:n], np.zeros(5*N)]
        r = lsq_linear(lhs, rhs, bounds=(-.8-rates, .8-rates), method='bvls', tol=1e-8).x
        v = (self.change@r).reshape(N, 5)
        return v/max(1., abs(v).max()/.6)

    def offers(self, x, q, prev, ref):
        body = Body.body(q, prev, ref)
        target = self.bank.predict(x, body)
        prior, rates = self.base(x, body)
        goals = [(target-prior)[:k] for k in (5, 10, 15)]
        for axis, scale in enumerate(np.repeat([.1, .030], 5)):
            v = scale*np.eye(10)[axis]
            goals.extend((v, -v))
        return np.stack([self.edit(g, rates) for g in goals])


def prepare():
    with np.load(P.OBS) as f:
        a = f['observations'][:, :2]
        ids = f['launch']
    controller = Preparation(Bank(set(ids)))
    changes = np.stack([controller.offers(b[:6], b[6:12], u[6:12], b[12:]) for u, b in a])
    assert changes.shape == (45, len(DIRECT)+len(SIGNED), N, 5)
    return changes, len(controller.bank.keys)


def apply(drive, edits):
    d = np.repeat(drive[None, :32], len(edits)+1, axis=0)
    d[1:, :N] += edits
    return d


def score(edits):
    # The evaluator alone gets the historical drive and integration state.
    a = P.F.referee()
    with np.load(P.REF) as f, np.load(P.OBS) as g:
        ref, public = dict(f), dict(g)
    out = []
    with H.U.Y.course(a), H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(a, 1)
        for i, edit in enumerate(edits):
            args = P.restore(a, i, 0, public, ref)
            d = apply(ref['prior'][i], edit)
            out.append(P.T.measure(sim, args, d)['legal'])
    y = np.array(out, bool)
    np.testing.assert_array_equal(y[:, 0], ref['legal'])
    return y


def report(y):
    orig = y[:, 0]
    saves = y & ~orig[:, None]
    lost = ~y & orig[:, None]
    pivot = 1+len(DIRECT)
    direct = {role: dict(legal=int(y[:, j].sum()), saved=int(saves[:, j].sum()),
                         lost=int(lost[:, j].sum())) for j, role in enumerate(DIRECT, 1)}
    s = direct['position_velocity']
    recoverable = np.flatnonzero(saves[:, pivot:].any(axis=1)).tolist()
    return dict(original=int(orig.sum()), direct=direct, accessible=recoverable,
                at_risk=int(lost[:, pivot:].any(axis=1).sum()),
                best_signed=int(y[:, pivot:].sum(axis=0).max()),
                advance=s['saved']-s['lost'] >= 3 and s['lost'] <= 2, selector=len(recoverable) >= 7)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    start = process_time()
    changes, n = prepare()
    y = score(changes)
    stats = report(y)
    print(stats, flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), training=n, stats=stats,
                                    awards=y.tolist(), cpu=process_time()-start))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('actions', nargs='+', choices=('design', 'run'))
    for action in parser.parse_args().actions:
        globals()[action]()
