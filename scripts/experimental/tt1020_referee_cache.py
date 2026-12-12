"""Reuse verified native launch prefixes in the TT951 training referee."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time
from types import SimpleNamespace

import mujoco
import numpy as np

from . import tt979_common_stroke as P, tt1005_stroke_observations as F
from . import tt524_snapshot_cache as native_state
from .tt4_transfer_trial import _hash, _read, _write

H = F.H
ROOT = Path('artifacts/tt1020_referee_cache')
CACHE = ROOT/'tt979-referee.npz'
REPORT = ROOT/'summary.json'


@dataclass(frozen=True)
class _Cut:
    state: np.ndarray
    received: bool
    args: tuple

    @classmethod
    def capture(cls, arena, args):
        state = np.empty(mujoco.mj_stateSize(arena.model, F.SPEC))
        mujoco.mj_getState(arena.model, arena.data, state, F.SPEC)
        return cls(state, arena._received_bounce, tuple(np.array(v, copy=True) for v in args))

    def restore(self, arena):
        mujoco.mj_setState(arena.model, arena.data, self.state, F.SPEC)
        arena._received_bounce = bool(self.received)
        np.testing.assert_array_equal(arena.joints, self.args[1])


def _world(slot):
    H.C.compiled()
    H.S.C.worker([slot])
    arena = H.S.M.WORLD[0][0]
    arena.max_steps = 1000000
    return arena


def _env(arena):
    return SimpleNamespace(engine=SimpleNamespace(predict=H.A.L.F.native.Rollout(arena, 1)))


def _drive_batch(drives):
    batch = np.array(drives, dtype=np.float64, copy=True)
    if batch.ndim != 3 or batch.shape[1:] != (H.C.N, 5) or not len(batch) or not np.isfinite(batch).all():
        raise ValueError('Expected at least one finite 32-by-5 drive')
    return batch


def _score(arena, env, cut, drives):
    cut.restore(arena)
    return H.C.teacher(env, drives, cut.args)


def _tt991_cuts():
    summary = _read(F.ROOT/'summary.json')
    if summary['protocol'] != _hash(F.PLAN) or any(
            _hash(f) != summary['files'][f.name] for f in (F.TEST, F.FIXTURE)):
        raise ValueError('TT1005 fixture integrity check failed')
    if _read(F.PLAN)['jobs'] != _read(H.PLAN)['jobs']:
        raise ValueError('TT1005 case order differs from TT991')
    with np.load(F.TEST, allow_pickle=False) as public, np.load(F.FIXTURE, allow_pickle=False) as sealed:
        gain, stride = public['gain'], public['stride']
        # In TT1005 each observation is camera, encoder, then joint reference.
        limits = public['public'][:, -2:, 6:]
        cuts = [_Cut(s, r, (gain, v[1, :6], v[0, :6], v[1, 6:], stride))
                for s, r, v in zip(sealed['opaque'], sealed['received'], limits, strict=True)]
    return cuts


def _tt979_sources():
    return [b for b in _read(P.PLAN)['jobs'] if b['train']]


def _tt979_key(arena, sources):
    files = [Path(__file__), P.PLAN, Path(P.__file__), Path(H.C.__file__),
             H.C.L.F.CPP, *(Path(b['job']['f']) for b in sources)]
    return np.array([mujoco.__version__, native_state.model_hash(arena.model), *map(_hash, files)])


def _write_tt979(key, cuts):
    ROOT.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=ROOT, suffix='.npz', delete=False) as tmp:
        path = Path(tmp.name)
    try:
        np.savez_compressed(path, key=key, state=np.stack([c.state for c in cuts]),
                            received=[c.received for c in cuts], gain=[c.args[0] for c in cuts],
                            q=[c.args[1] for c in cuts], prev=[c.args[2] for c in cuts],
                            ref=[c.args[3] for c in cuts], stride=[c.args[4] for c in cuts])
        path.replace(CACHE)
    finally:
        path.unlink(missing_ok=True)


def _load_tt979(key):
    with np.load(CACHE, allow_pickle=False) as sealed:
        if not np.array_equal(sealed['key'], key):
            raise ValueError('TT979 fixture must be rebuilt for these inputs')
        fields = [sealed[name] for name in ('state', 'received', 'gain', 'q', 'prev', 'ref', 'stride')]
        return [_Cut(state, r, tuple(args)) for state, r, *args in zip(*fields, strict=True)]


def evaluate(dataset, drives, slot=3):
    """Score precomputed referee interventions and return only legal awards in input order.

    TT991 follows its protocol order. TT979 includes its two declared training
    cuts in protocol order. This entry point is for the evaluator process.
    """
    batches = [_drive_batch(row) for row in drives]
    arena = _world(slot)
    if dataset == 'tt991':
        cuts, course = _tt991_cuts(), H.U.Y.course
    elif dataset == 'tt979':
        cuts, course = _load_tt979(_tt979_key(arena, _tt979_sources())), P.U.Y.course
    else:
        raise ValueError('Expected tt991 or tt979')
    if len(batches) != len(cuts):
        raise ValueError(f'Expected a drive batch for each of the {len(cuts)} cuts')
    with course(arena), H.S.C.NEAR.local.partner.enabled([]):
        env = _env(arena)
        return [_score(arena, env, cut, batch)[0] for cut, batch in zip(cuts, batches, strict=True)]


def _replay(arena, point, start, stop, advance):
    if start == 0:
        arena.launch(point['shot'], card=point['card'])
        arena.partner.reset(seed=point['card']['seed'])
    for u in point['actions'][start:stop]:
        end, cap, _ = advance(arena, np.asarray(u))
        if end or cap:
            raise ValueError('Archived action prefix terminated before its cut')


def _tt991_audit(arena):
    plan = _read(H.PLAN)
    history = _read(H.ROOT/'summary.json')
    motor = H.U.Y.motor('early')
    keys, drives, delta = H.bank(motor, plan)
    cuts = _tt991_cuts()
    batches, prefix_cpu, restored_cpu, direct_cpu, snapshots = [], 0., 0., 0., 0
    legal_count = 0
    # Sample the first cut plus a point with multiple cuts after partner replies.
    compare = {0, next(i for i, b in enumerate(plan['jobs']) if len(b['cases']) >= 3)}
    with H.U.Y.course(arena), H.S.C.NEAR.local.partner.enabled([]):
        isolated = _env(arena)
        for i, job in enumerate(plan['jobs']):
            point = _read(Path(job['f']))['points'][job['j']]
            path = H.path(i)
            if _hash(path) != history['files'][i]:
                raise ValueError('TT991 historical scores changed')
            t = 0
            for c, row in zip(job['cases'], _read(path)['rows'], strict=True):
                k = c['k']
                base, args = H.original(motor, point, k)
                key = np.asarray(c['key'])
                shifted = np.array([H.align(d, (x[0]-key[0])*H.U.R.SCALE[0])
                                    for d, x in zip(delta, keys, strict=True)])
                batch = np.concatenate([base[None], drives, base+delta, base+shifted])
                cut = cuts[len(batches)]
                start = process_time()
                restored = _score(arena, isolated, cut, batch)
                restored_cpu += process_time()-start
                expected = [row['prior'], *np.asarray(row['offers']).ravel()]
                np.testing.assert_array_equal(restored[0], expected)
                batches.append(len(batch))
                legal_count += np.sum(restored[0])
                if i not in compare:
                    continue
                # A second data object preserves the uninterrupted reference prefix.
                start = process_time()
                saved_data = arena.data
                if t == 0:
                    direct_data = mujoco.MjData(arena.model)
                    direct_received = False
                arena.data, arena._received_bounce = direct_data, direct_received
                stop = point['windows'][k]['t']+F.CUT
                _replay(arena, point, t, stop, H.A.O.advance)
                t = stop
                live = _Cut.capture(arena, args)
                prefix_cpu += process_time()-start
                np.testing.assert_array_equal(live.state, cut.state)
                np.testing.assert_equal(live.received, cut.received)
                start = process_time()
                direct = H.C.teacher(isolated, batch, args)
                direct_cpu += process_time()-start
                for actual, expected in zip(restored, direct, strict=True):
                    np.testing.assert_array_equal(actual, expected)
                snapshots += 1
                direct_received = arena._received_bounce
                arena.data = saved_data
    return dict(cuts=len(batches), candidate_labels=sum(batches), candidate_awards=int(legal_count),
                fresh_replay_cuts=snapshots, fresh_replay_prefix_cpu=prefix_cpu,
                fresh_replay_teacher_cpu=direct_cpu, restored_teacher_cpu=restored_cpu,
                original_cpu=history['cpu'])


def _tt979_audit(arena):
    history = _read(P.ROOT/'summary.json')
    fit_file = P.ROOT/'fit.json.gz'
    if history['protocol'] != _hash(P.PLAN) or history['fit'] != _hash(fit_file):
        raise ValueError('TT979 historical fit changed')
    sources = _tt979_sources()
    key = _tt979_key(arena, sources)
    motor = P.A.G.motor('combined')
    cuts, drives, prefix_cpu = [], [], 0.
    with P.U.Y.course(arena), P.S.C.NEAR.local.partner.enabled([]):
        for b in sources:
            point = P.A.episode(b['job'])
            c = b['c']
            window = point['windows'][c['k']]
            lead, x = P.T.V.cue(window)
            if lead != c['lead'] or x.tolist() != c['key']:
                raise ValueError('TT979 public cue changed')
            start = process_time()
            _replay(arena, point, 0, window['t']-lead, P.T.O.advance)
            prefix_cpu += process_time()-start
            drive, args = P.T.Q.block(motor, point, c['k'], lead)
            cuts.append(_Cut.capture(arena, args))
            drives.append(drive)
        _write_tt979(key, cuts)
        start = process_time()
        cached = _load_tt979(key)
        load_cpu = process_time()-start
        for cut, reloaded in zip(cuts, cached, strict=True):
            np.testing.assert_array_equal(cut.state, reloaded.state)
        env = _env(arena)

        def assessor(cut):
            def assess(offers):
                return _score(arena, env, cut, offers)[:2]
            return assess

        for b, d, cut in zip(sources, drives, cached, strict=True):
            np.testing.assert_equal(assessor(cut)(d[None])[0][0], b['c']['paid'])
        start = process_time()
        fit = P.fit([(d, assessor(cut)) for d, cut in zip(drives, cached, strict=True)], _read(P.PLAN)['seed'])
        teacher_cpu = process_time()-start
    expected = _read(fit_file)
    del expected['protocol']
    if fit != expected:
        raise ValueError('TT979 restored experiment changed the training trace')
    return dict(cuts=len(cached), exact_fit_trace=True, rounds=len(fit['history']),
                candidate_labels=sum(sum(map(len, row['legal'])) for row in fit['history']),
                replay_prefix_cpu=prefix_cpu, cache_load_cpu=load_cpu, restored_fit_cpu=teacher_cpu,
                original_cpu=history['cpu'], cache_hash=_hash(CACHE))


def audit(slot):
    arena = _world(slot)
    tt979 = _tt979_audit(arena)
    print('tt979', tt979, flush=True)
    tt991 = _tt991_audit(arena)
    print('tt991', tt991, flush=True)
    _write(REPORT, dict(tt979=tt979, tt991=tt991, script=_hash(Path(__file__))))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--slot', type=int, default=3)
    audit(parser.parse_args().slot)
