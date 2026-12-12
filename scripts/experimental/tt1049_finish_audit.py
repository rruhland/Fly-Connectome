"""How much of an observed post-preparation continuation restores the live outcome?"""
from pathlib import Path
from time import process_time

import numpy as np
from unittest.mock import patch

from . import tt1049_live_preparation as L
from .tt4_transfer_trial import _hash, _read, _write

T, H = L.T, L.H
ROOT = L.ROOT


def run():
    start = process_time()
    arena = T.E.P.F.referee()
    s = _read(T.ROOT/'summary.json')
    live = _read(ROOT/'summary.json')
    rates = _read(ROOT/'rates.json')['stats']['witnesses']
    with np.load(T.E.P.OBS) as f:
        gain, stride = f['gain'], f['stride']
    body = T.E.Body.body
    result = []
    with H.U.Y.course(arena), H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(arena, 1)
        for c, v in zip(live['rows'], rates, strict=True):
            i = c['row']
            assert i == v['i']
            g = s['rows'][i]['i']
            b = sum(r['i'] == g for r in s['rows'][:i])
            pt = _read(Path(c['file']))['points'][c['j']]
            w = pt['windows'][c['k']]
            path = ROOT/f'case-{i:03}.json.gz'
            assert _hash(path) == c['digest']
            z = _read(path)
            prior, history = w['ticks'], z['history']
            pre = w['pre'][-1]
            args = (gain, np.array(prior[0]['q']), np.array(pre['q']), np.array(prior[0]['ref']), stride)
            src = T.ROOT/f'cuts-{g:02}.npz'
            assert _hash(src) == s['files'][src.name]
            with np.load(src) as f:
                T.cache._Cut(f['state'][b], f['bounce'][b], args).restore(arena)

            def drive(obs, tape):
                d = np.zeros((32, 5))
                for j, (r, u) in enumerate(zip(obs[:32], tape)):
                    prev = obs[j-1] if j else pre
                    d[j] = np.array(u[:5])+gain@body(r['q'], prev['q'], r['ref'])
                return d

            original = drive(prior, pt['actions'][w['t']:])
            actual = drive(history, z['tape'])
            branches = np.array([np.vstack((actual[:n], original[n:])) for n in range(6, 33)])
            trace = np.full((len(branches), 120, 17), np.nan)
            call = sim.trajectories
            def traced(*a, **kwargs):
                return call(*a, traces=trace, **kwargs)
            with patch.object(sim, 'trajectories', traced):
                trial = T.E.P.T.measure(sim, args, branches)
            y = trial['legal']
            assert y[0] == v['awards'][2]
            mismatch = None
            if y[-1] != c['live']:
                # Audit whether the exact signed movement also differs in the physics.
                arena.launch(pt['shot'], card=pt['card'])
                arena.partner.reset(seed=pt['card']['seed'])
                events = []
                for idx, u in enumerate(pt['actions'][:w['t']]+z['tape']):
                    if idx == w['t']:
                        live_cut = T.cache._Cut.capture(arena, ())
                        with np.load(src) as f:
                            np.testing.assert_array_equal(live_cut.state, f['state'][b])
                    _, cap, info = L.O.advance(arena, u)
                    assert not cap
                    if idx >= w['t']:
                        events.extend(info['events'])
                assert L.digest_json(arena.events) == z['verified']['events']
                through = z['verified']['hit']-w['t']
                actual_q = np.array([r['q'][:5] for r in history[:through]])
                discrepancy = abs(trace[-1, :through, 6:11]-actual_q).max(axis=1)
                mismatch = dict(native=events, model_exit=trial['exit'][-1].tolist(),
                        model_landing=trial['landing'][-1].tolist(), precontact_error=discrepancy.tolist())
            later = np.flatnonzero(y != c['live'])
            n = (int(7+later[-1]) if len(later) else 6) if y[-1] == c['live'] else None
            # Compare the fixed continuation's command under the actual observed body.
            j = next((j for j in range(6, min(len(history), 32))
                      if np.max(abs(np.clip(original[j]-gain@body(history[j]['q'], history[j-1]['q'],
                              history[j]['ref']), -.8, .8)-np.array(z['tape'][j][:5]))) > 1e-8), None)
            hit = z['verified']['hit']
            result.append(dict(row=i, live=c['live'], first_late_difference=j,
                               hit=hit-w['t'] if hit is not None else None,
                               stable_from=n, awards=y.tolist(), mismatch=mismatch))
    print([(r["row"], r["stable_from"]) for r in result])
    files = [Path(__file__), ROOT/'rates.json', ROOT/'summary.json', T.ROOT/'summary.json']
    _write(ROOT/'finish.json', dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
                                    rows=result, cpu=process_time()-start))


if __name__ == '__main__':
    run()
