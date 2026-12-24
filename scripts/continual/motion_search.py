"""CL936. Paired offline search with and without learned motion before the cue."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import effect_practice, joint_pace_trials as earlier
from .joint_pace_trials import pace, base, memory, prior
from .first_move_trials import load, digest, engine, worker, states

ROOT = Path('artifacts/cl936_motion_search')
ROLES = ('wait', 'pace', 'wait_random', 'pace_random')
SCALE = np.array([.128, .089, .085, .156, .137, .012, .012, .011, .023, .018, 1.9])


def cost(result):
    # Native teacher only. Approximate flight term follows TT1550.
    a, f = result['approach'], result['exit']
    gap = np.linalg.norm(a[:, 1:4]-a[:, 4:7], axis=1)
    vy, vz = f[:, 3], f[:, 4]
    dt = (vz+np.sqrt(np.maximum(.01, vz*vz+19.62*(f[:, 7]-.78))))/9.81
    land = f[:, 5:7]+f[:, 2:4]*(dt/(1+.09*dt*np.maximum(0, vy)))[:, None]
    error = np.linalg.norm(land-[0., .73], axis=1)+.12*abs(vy-4.)
    quality = np.minimum(error, 5.)+np.minimum(10.*gap, 3.)
    return np.where(result['legal'], quality-10.,
                    np.where(a[:, 18] == 1, quality, 10.+28.*gap))


def search(code, noise, feedback, evaluate):
    center, cov = np.zeros(11), np.eye(11)
    history, losses = [], []
    for eps in noise:
        z = center+eps@np.linalg.cholesky(cov).T
        history.extend(z)
        losses.extend(evaluate(code+SCALE*z))
        if feedback:
            elite = np.array(history)[np.argsort(losses, kind='stable')[:5]]
            center = elite.mean(0)
            cov = .32*cov+.68*np.cov(elite.T)+.025*np.eye(11)
    return code+SCALE*np.array(history), np.array(losses)


def tapes(codes, rate, lead, clock, ref, limits):
    prefix, q, velocity = pace.begin(rate, lead, ref, limits)
    return np.stack([np.vstack([prefix, pace.finish(c, clock, ref, q, velocity, limits)])
                     for c in codes])


def practice(simulate, decode, code, noise, feedback):
    hits, legal = [], []

    def evaluate(codes):
        result = simulate(decode(codes), 0.)
        hits.extend(result['approach'][:, 18] == 1)
        legal.extend(result['legal'].astype(bool))
        return cost(result)

    codes, losses = search(code, noise, feedback, evaluate)
    batch = decode(codes)
    selected = np.flatnonzero(legal)
    stable = np.zeros(len(batch), bool)
    tests = []
    if len(selected):
        tests = [simulate(batch[selected], dz)['legal'].astype(bool).tolist() for dz in (-.001, .001)]
        stable[selected] = np.all(tests, axis=0)
    best = np.argmin(losses.reshape(len(noise), -1), axis=1)+np.arange(len(noise))*noise.shape[1]
    return dict(hit=np.array(hits).tolist(), legal=np.array(legal).tolist(), stable=stable.tolist(),
                tests=tests, costs=losses.tolist(), best=best.tolist(), codes=codes[best].tolist(),
                stamp=prior.stamp(batch))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (memory, prior, effect_practice.flight, states, states.capture,
        engine, worker, engine.access, engine.access.stand, engine.native, advance, advance.a, t, t.A, long,
        long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    index, bank, excluded, _ = earlier.inputs(files)
    faults = {(r['id'], r['leg']): r for i in range(4)
              for r in load(effect_practice.ROOT/f'case-{i}.json.gz', files)['rows']
              if r['game'] >= 24 and not r['legal'][0]}
    assert len(faults) == 19
    controls = load(earlier.ROOT/f'case-{slot}.json.gz', files)['rows']
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for b, (s, p, tick, j, r, h) in zip(controls, states.cases(slot, files), strict=True):
                uid = p['card']['id']
                assert (uid, j) == (b['id'], b['leg']) and uid not in excluded
                if (uid, j) not in faults:
                    continue
                old = faults[uid, j]
                record = index[uid, j]
                lead = r['tick']-tick
                assert lead == record['lead'] and b['active'] and b['match']
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                ref, f = np.array(h['ref'][:5]), np.array(r['choice']['f'])
                idx, w = memory.address(bank[0], f)
                code = w@bank[1][idx]
                np.testing.assert_array_equal(code, old['code'])
                noise = np.random.default_rng(936000+b['game']).normal(size=(6, 16, 11))
                noise[0, 0] = 0.
                rate = np.array(record['pred']['carry'])
                scores = {}

                def simulate(batch, dz):
                    assert abs(batch).max() <= .8
                    case = t.A.shifted(a, cut, dz) if dz else cut
                    return advance.extended(a, sim, case, False, batch)[0]

                with engine.native.source.surface(a, sim, engine.LEVELS['regular']), \
                        patch.object(advance, 'LEAD', 14+lead):
                    for role in ROLES:
                        def decode(codes):
                            speed = rate if role.startswith('pace') else np.zeros(5)
                            return tapes(codes, speed, lead, 60*f[2], ref, hand.limits)
                        scores[role] = practice(simulate, decode, code, noise, role in ROLES[:2])
                v = scores['pace']
                assert v['legal'][0] == b['wins'][0][1] and v['hit'][0] == b['contacts'][0][1]
                if v['legal'][0]:
                    assert [x[0] for x in v['tests']] == [x[1] for x in b['wins'][1:]]
                rows.append(dict(id=uid, leg=j, game=b['game'], lead=lead, rate=rate.tolist(),
                                 f=f.tolist(), ref=ref.tolist(), code=code.tolist(), scores=scores))
                print(slot, b['game'], [sum(scores[k]['stable']) for k in ROLES], flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
