"""CL917. Counterfactual stroke tests, including diagnostic future information."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import stroke_states as states, intercept_memory_trials as prior
from .stroke_states import ROOT
from .intercept_memory_trials import engine, worker, load, digest, practice, memory

ROLES = ('carry', 'initial', 'later', 'teacher', 'teacher_later')
PERTURB = np.eye(11)[[0, 1, 2, 3, 4, 10]] * np.array([.06]*10+[.5])
OFFSETS = np.vstack((PERTURB, -PERTURB))


def replay(bank, f, ref, limits, revision):
    u = memory.read(bank, f, ref, limits)
    if revision['length'] > 4 or not revision['changed']:
        return u
    delta = revision['gain']*(revision['weight']*np.array(revision['delta']))
    v = memory.read(bank, f+delta, ref, limits)
    k = states.source.revise.K
    v[k:2*k] += (v[:k]-u[:k]).mean(0)
    v[:k] = u[:k]
    return np.clip(v, -.8, .8)


def candidates(bank, r, ref, limits, teacher):
    f = np.array(r['choice']['f'])
    z = r['revision']
    later = np.array(z['later'])
    u = replay(bank, f, ref, limits, z)
    batch = [u, memory.read(bank, f, ref, limits), memory.read(bank, later, ref, limits),
             teacher(f), teacher(later)]
    idx, w = memory.address(bank[0], f)
    code = w@bank[1][idx]
    if z['length'] > 4:
        batch.extend(memory.decode(code+x, 60*f[2], ref, limits) for x in OFFSETS)
    return np.stack(batch), code


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    fit = practice.fit
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP, body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (memory, prior, practice, fit, states, states.capture,
        states.source.revise, engine, worker, engine.access, engine.access.stand, engine.native,
        advance, advance.a, t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, body))
    bank, excluded, _ = prior.training(files)
    cap = fit.speeds(load(fit.PRACTICE, files)['games'])
    arm, shift = body.Arm(), engine.load_shift()
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a), patch.object(advance, 'LEAD', 14):
            for s, p, tick, j, r, h in states.cases(slot, files):
                uid = p['card']['id']
                assert uid not in excluded
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                ref = np.array(h['ref'][:5])

                def teacher(f):
                    z, _ = fit.solve(arm, shift, ref, cap, f, limits)
                    return np.clip(fit.rates(z[None], ref, cap, 60*f[2], limits)[0], -.8, .8)

                batch, code = candidates(bank, r, ref, limits, teacher)
                n = min(46, len(p['actions'])-tick, r.get('recovery', tick+46)-tick)
                assert n > 0 and np.max(abs(batch)) <= .8
                np.testing.assert_array_equal(np.asarray(p['actions'][tick:tick+n])[:, :5], batch[0, :n])
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    out, _ = advance.extended(a, sim, cut, False, batch)
                    legal = out['legal'].astype(bool)
                    hit = out['approach'][:, 18] == 1
                    shot = p['placements']['delivered'][j]
                    assert legal[0] == shot['near_landed'] and hit[0] == (shot['near_contact'] is not None), (uid, j)
                    wins = [legal.tolist()]
                    for offset in (-.001, .001):
                        shifted = t.A.shifted(a, cut, offset)
                        more, _ = advance.extended(a, sim, shifted, False, batch[:len(ROLES)])
                        wins.append(more['legal'].astype(bool).tolist())
                rows.append(dict(id=uid, game=int(s['index'][0]), leg=j, total=p['offers']-1,
                    f=r['choice']['f'], later=r['revision']['later'], length=r['revision']['length'],
                    code=code.tolist(), wins=wins, contact=hit.tolist(), stamp=prior.stamp(batch)))
                if j == p['offers']-1:
                    print(slot, uid, len(rows), flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
