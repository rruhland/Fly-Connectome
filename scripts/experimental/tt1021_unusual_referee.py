"""Reuse TT994's unusual +6 approaches in an isolated TT951 referee."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time

import mujoco
import numpy as np

from . import tt994_mixed_reflex as G, tt1020_referee_cache as R
from .tt4_transfer_trial import _hash, _read, _write

H = R.H
ROOT = Path('artifacts/tt1021_unusual_referee')
PLAN = ROOT/'protocol.json'
PUBLIC = ROOT/'approaches.npz'
FIXTURE = ROOT/'referee.npz'
SUMMARY = ROOT/'summary.json'
CUT = 6


def _npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def design():
    """Publish enrollment and observations before running any interventions."""
    ROOT.mkdir(exist_ok=True)
    prior = G.ROOT/'prior.json'
    archive = _read(prior)
    if archive['protocol'] != _hash(G.PLAN):
        raise ValueError('TT994 prior archive differs from its protocol')
    support = _read(G.Gate.CHECKPOINT)
    if support['cutoff'] != _read(H.H.PLAN)['cutoff']:
        raise ValueError('TT994 and TT991 use different optical cutoffs')
    distance = G.Gate.support()
    motor = G.Y.motor('early')
    pins, jobs, observations, commands = {}, [], [], []
    for i, digest in zip(_read(G.PLAN)['indices'], archive['files'], strict=True):
        path = G.ROOT/f'prior-{i:02}.json.gz'
        if _hash(path) != digest:
            raise ValueError(f'TT994 archived game changed: {path}')
        pins[str(path)] = digest
        game = _read(path)
        for j, point in enumerate(game['points']):
            cases = []
            for k, (window, credit) in enumerate(zip(point['windows'], point['credit'], strict=True)):
                ticks = window['ticks'][:CUT+1]
                if len(ticks) <= CUT or H.U.H.view(ticks[CUT]['x']) is None:
                    continue
                key = H.project(window)
                ratio = distance(key)
                if ratio <= 1.:
                    continue
                t = window['t']
                cases.append(dict(row=len(observations), k=k, t=t+CUT, key=key.tolist(),
                                  dist=ratio*support['cutoff'], paid=credit['legal']))
                observations.append([np.r_[v['x'] if v['x'] is not None else np.full(6, np.nan),
                                          v['q'], v['ref']] for v in ticks])
                commands.append(point['actions'][t:t+CUT])
            if cases:
                jobs.append(dict(f=str(path), i=i, j=j, cases=cases))
    _npz(PUBLIC, public=observations, actions=commands, gain=motor.actor.gain, stride=motor.limits[0])
    for path in (Path(__file__), Path(G.__file__), Path(R.__file__), G.PLAN, prior, H.H.PLAN,
                 G.Gate.BANK, G.Gate.CHECKPOINT, PUBLIC):
        pins[str(path.resolve().relative_to(Path.cwd()))] = _hash(path)
    _write(PLAN, dict(pins=pins, jobs=jobs, cutoff=support['cutoff'], n=len(observations),
                      method='All TT994 prior role cuts above the TT991 fifth-neighbor optical '
                             'cutoff at +6. Public data end at +6. A separate training referee '
                             'runs proposed drives from the same arrival, scores legal returns, '
                             'and compares against native replay.'))
    print(f'{len(observations)} approaches from {len(jobs)} points', flush=True)


def _plan():
    plan = _read(PLAN)
    if any(_hash(Path(name)) != digest for name, digest in plan['pins'].items()):
        raise ValueError('TT1021 source changed after enrollment')
    return plan


@cache
def _bound_worker():
    """There is one TT516 native worker per process."""
    return R._world(3)


def _worker(slot):
    if slot != 3:
        raise ValueError('Run TT1021 on assigned native worker core 3')
    return _bound_worker()


def _batches(base):
    # Fixed drive probes used only to check restore parity against live TT951.
    edit = np.zeros_like(base)
    edit[:10] = .15*np.array([1., -.5, -.75, .25, .5])
    return np.stack([base, base+edit, base-edit])


def _public_args():
    with np.load(PUBLIC, allow_pickle=False) as f:
        gain, stride, public = [f[n] for n in ('gain', 'stride', 'public')]
    return [(gain, x[6, 6:12], x[5, 6:12], x[6, 12:], stride) for x in public]


def _load_cuts(plan):
    info = _read(SUMMARY)
    if info['protocol'] != _hash(PLAN) or info['fixture'] != _hash(FIXTURE) or not info['exact']:
        raise ValueError('TT1021 native fixture has changed or its audit is incomplete')
    with np.load(FIXTURE, allow_pickle=False) as f:
        states, received = f['state'], f['received']
    cuts = [R._Cut(s, r, a) for s, r, a in zip(states, received, _public_args(), strict=True)]
    if len(cuts) != plan['n']:
        raise ValueError('TT1021 case and fixture counts differ')
    return cuts


@contextmanager
def referee(slot=3):
    """Open an evaluator session and score ordered, precomputed drive batches."""
    plan = _plan()
    arena = _worker(slot)
    with G.course(arena), H.S.C.NEAR.local.partner.enabled([]):
        env = R._env(arena)
        cuts = _load_cuts(plan)

        def score(batches):
            drives = [R._drive_batch(x) for x in batches]
            if len(drives) != len(cuts):
                raise ValueError(f'Expected {len(cuts)} ordered TT1021 batches')
            return np.array([R._score(arena, env, c, d)[0] for c, d in zip(cuts, drives, strict=True)])

        yield score


def _progress(i):
    return ROOT/f'build-{i:02}.npz'


def _prepare_game(arena, env, i, jobs, args, motor):
    path = _progress(i)
    protocol = _hash(PLAN)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if f['protocol'].item() != protocol:
                raise ValueError(f'TT1021 partial run used different inputs: {path}')
        return
    game = _read(Path(jobs[0]['f']))
    cuts, scores, offers, paid, prefix, direct = [], [], [], [], 0., 0.
    for job in jobs:
        point = game['points'][job['j']]
        t = 0
        for c in job['cases']:
            row = c['row']
            start = process_time()
            R._replay(arena, point, t, c['t'], H.A.O.advance)
            prefix += process_time()-start
            t = c['t']
            base, expected = H.original(motor, point, c['k'])
            for a, b in zip(args[row], expected, strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(arena.joints, args[row][1])
            cuts.append(R._Cut.capture(arena, args[row]))
            offer = _batches(base)
            start = process_time()
            scores.append(H.C.teacher(env, offer, args[row]))
            direct += process_time()-start
            offers.append(offer)
            paid.append(c['paid'])
    names = ('legal', 'cost', 'rates')
    _npz(path, protocol=protocol, state=[c.state for c in cuts], received=[c.received for c in cuts],
         proposed=offers, paid=paid, cpu=[prefix, direct], **dict(zip(names, zip(*scores), strict=True)))
    print(i, 'cuts', len(cuts), 'prefix CPU', round(prefix, 2), flush=True)


def prepare(slot=3):
    plan = _plan()
    arena = _worker(slot)
    args = _public_args()
    motor = G.Y.motor('early')
    games = sorted({job['i'] for job in plan['jobs']})
    state, received, mismatch, base = [], [], [], []
    prefix, direct, restored = 0., 0., 0.
    with G.course(arena), H.S.C.NEAR.local.partner.enabled([]):
        env = R._env(arena)
        for i in games:
            jobs = [job for job in plan['jobs'] if job['i'] == i]
            _prepare_game(arena, env, i, jobs, args, motor)
        for i in games:
            with np.load(_progress(i), allow_pickle=False) as f:
                p, d = f['cpu']
                prefix += p
                direct += d
                fields = ('state', 'received', 'proposed', 'legal', 'cost', 'rates', 'paid')
                for s, b, q, legal, cost, rates, paid in zip(*(f[n] for n in fields), strict=True):
                    row = len(state)
                    cut = R._Cut(s, b, args[row])
                    start = process_time()
                    actual = R._score(arena, env, cut, q)
                    restored += process_time()-start
                    for a, e in zip(actual, (legal, cost, rates), strict=True):
                        np.testing.assert_array_equal(a, e)
                    if legal[0] != paid:
                        mismatch.append(row)
                    state.append(s)
                    received.append(b)
                    base.append(bool(legal[0]))
    np.testing.assert_equal(len(state), plan['n'])
    _npz(FIXTURE, state=state, received=received)
    summary = dict(protocol=_hash(PLAN), public=_hash(PUBLIC), fixture=_hash(FIXTURE),
                   cuts=len(state), exact=True, exact_proposals=3*len(state),
                   original_agreement=len(state)-len(mismatch), disagreement_rows=mismatch,
                   teacher_original=base, prefix_cpu=prefix, direct_teacher_cpu=direct,
                   restored_teacher_cpu=restored)
    _write(SUMMARY, summary)
    for i in games:
        _progress(i).unlink()
    print(summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('design', 'prepare'))
    command = parser.parse_args().command
    globals()[command]()
