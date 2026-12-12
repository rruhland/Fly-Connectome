"""Private TT951 variant. Enforce joint limits at the native physics substeps."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1049_live_preparation as L
from .tt4_transfer_trial import _hash, _read, _write

T, H = L.T, L.H
P, C = T.E.P, H.C
ROOT = L.ROOT


@lru_cache(maxsize=1)
def compiled():
    """Plug into TT951.teacher or TT1035.measure by locally patching TT951.compiled."""
    f = C.L.F
    base = C.B.inject
    marker = 'reference[j] = std::clamp(reference[j] + params[15+j]'
    assert f.FEEDBACK.count(marker) == 1 and C.N == 32
    feedback = 'double issued[6] = {};\n' + f.FEEDBACK.replace(
        marker, 'issued[j] = std::clamp(u,-.8,.8);\n                        '+marker)

    def inject(src):
        code = base(src)
        marker = 'const double rate = std::clamp((target_ctrl - d->ctrl[motor])'
        assert code.count(marker) == 1 and code.count('issued[j]') == 1
        return code.replace(marker, 'const double rate = (t < 32 && j < 5) ? issued[j] : '
                                    'std::clamp((target_ctrl - d->ctrl[motor])')
    with patch.object(f, 'FEEDBACK', feedback), patch.object(C.B, 'inject', inject):
        return C.compiled.__wrapped__()


def trajectory(sim, args, d, horizon, true_q):
    trace = np.full((1, 120, 17), np.nan)
    call = sim.trajectories

    def logged(*a, **kwargs):
        return call(*a, traces=trace, **kwargs)

    with patch.object(sim, 'trajectories', logged):
        trial = P.T.measure(sim, args, d[None])
    error = float(abs(trace[0, :horizon, 6:11]-true_q).max())
    assert np.isfinite(error)
    return dict(legal=bool(trial['legal'][0]), error=error, exit=trial['exit'][0, 2:5].tolist())


def contexts(s):
    with np.load(P.OBS) as f:
        gain, stride = f['gain'], f['stride']
    for j, source in enumerate(_read(T.PLAN)['sources']):
        src = T.ROOT/f'cuts-{j:02}.npz'
        assert _hash(src) == s['files'][src.name]
        with np.load(src) as f:
            states = iter(zip(f['state'], f['bounce'], strict=True))
            for pt in _read(Path(source))['points']:
                for w in pt['windows']:
                    first, prev = w['ticks'][0], w['pre'][-1]
                    args = (gain, np.array(first['q']), np.array(prev['q']), np.array(first['ref']), stride)
                    state, flag = next(states)
                    yield T.cache._Cut(state, flag, args), prev, w['ticks'], pt['actions'][w['t']:]
            assert next(states, None) is None


def direct(gain, pre, obs, tape):
    drive = np.zeros((32, 5))
    for j, (r, u) in enumerate(zip(obs[:32], tape)):
        prev = obs[j-1] if j else pre
        drive[j] = np.array(u[:5])+gain@T.E.Body.body(r['q'], prev['q'], r['ref'])
    return drive


def run():
    start = process_time()
    a = P.F.referee()
    old, new = C.compiled(), compiled()
    s = _read(T.ROOT/'summary.json')
    witnesses = {v['row']:v for v in _read(ROOT/'summary.json')['rows']}
    results, live = [], []
    with H.U.Y.course(a), H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(a, 1)
        for i, ((cut, prev, obs, tape), row) in enumerate(zip(contexts(s), s['rows'], strict=True)):
            cut.restore(a)
            drive = direct(cut.args[0], prev, obs, tape)
            with patch.object(C, 'compiled', lambda: new):
                paid = bool(P.T.measure(sim, cut.args, drive[None])['legal'][0])
            results.append(dict(i=i, original=row['paid'], old=row['awards'][0], new=paid))
            if i not in witnesses:
                continue
            path = ROOT/f'case-{i:03}.json.gz'
            assert _hash(path) == witnesses[i]['digest']
            z = _read(path)
            # Recover the absolute onset from the signed game archive.
            pt = _read(Path(witnesses[i]['file']))['points'][row['j']]
            horizon = z['verified']['hit']-pt['windows'][row['k']]['t']
            q = np.array([r['q'][:5] for r in z['history'][:horizon]])
            d = direct(cut.args[0], prev, z['history'], z['tape'])
            values = {}
            for key, op in [('old', old), ('new', new)]:
                with patch.object(C, 'compiled', lambda: op):
                    values[key] = trajectory(sim, cut.args, d, horizon, q)
            live.append(dict(i=i, actual=z['verified']['legal'], **values))
    stats = {k:[r['i'] for r in results if r['original'] != r[k]] for k in ('old', 'new')}
    assert stats['old'] == s['stats']['disagree']
    print(stats, live, flush=True)
    files = [Path(__file__), Path(C.__file__), Path(C.L.F.__file__), C.L.F.CPP,
             Path(P.T.__file__), ROOT/'summary.json', ROOT/'finish.json', T.ROOT/'summary.json', L.PLAN]
    _write(ROOT/'limits.json', dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
              disagreements=stats, witnesses=live, results=results, cpu=process_time()-start))


if __name__ == '__main__':
    run()
