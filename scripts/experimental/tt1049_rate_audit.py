"""Check the impact of saturating the base command before the six-command edit."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1049_live_preparation as L
from .tt4_transfer_trial import _hash, _read, _write

T, H = L.T, L.H
P, C = T.E.P, H.C
ROOT = L.ROOT


def compiler():
    """Compile TT951 with six additive commands following base-rate clipping."""
    f = C.L.F
    marker = 'reference[j] = std::clamp(reference[j] + params[15+j]'
    assert f.FEEDBACK.count(marker) == 1 and C.N == 32 and T.E.N == 6
    update = 'if (t < 6) u = std::clamp(u,-.8,.8) + params[95+t*5+j];\n                        '
    with patch.object(f, 'FEEDBACK', f.FEEDBACK.replace(marker, update+marker)):
        return C.compiled.__wrapped__()


def score(sim, args, drive, delta, compiled):
    # A zero second edit reproduces the old rate order for comparison.
    d = np.stack([drive, drive, drive])
    d[1, :6] += delta
    trace = np.full((3, 120, 17), np.nan)
    call = sim.trajectories

    def run(buf, *a, **kwargs):
        start = 6*C.N+95
        tail = buf.reshape(3, -1)[:, start:start+30]
        assert not tail.any()
        tail[2] = delta.ravel()
        return call(buf, *a, **kwargs, traces=trace)

    with patch.object(C, 'compiled', lambda: compiled), patch.object(sim, 'trajectories', run):
        y = P.T.measure(sim, args, d)['legal']
    return y.tolist(), trace[2, :7, 6:11]


def policy(agent, x, q, prev, ref):
    return L.correction(agent, x, q, prev, ref)


def practice(agent, arena, sim, compiled):
    with np.load(P.REF) as f, np.load(P.OBS) as g:
        ref, public = dict(f), dict(g)
    old = _read(T.POLICY)['awards']
    rows = []
    for i, w in enumerate(public['observations']):
        args = P.restore(arena, i, 0, public, ref)
        delta = policy(agent, w[1, :6], *args[1:4])
        y, _ = score(sim, args, ref['prior'][i, :32], delta, compiled)
        assert y[:2] == [old[i][0], old[i][2]]
        rows.append(dict(i=i, awards=y))
    return rows


def transfer(agent, arena, sim, compiled):
    s = _read(T.ROOT/'summary.json')
    witnesses = {v['row']:v for v in _read(ROOT/'summary.json')['rows']}
    rows, offsets = [], {}
    for i, v in enumerate(s['rows']):
        j = v['i']
        idx = offsets.get(j, 0)
        offsets[j] = idx+1
        if not v['trigger']:
            continue
        source = T.ROOT/f'cuts-{j:02}.npz'
        assert _hash(source) == s['files'][source.name]
        with np.load(source) as f:
            state, flag = f['state'][idx], f['bounce'][idx]
        pt = _read(T.B.ROOT/f'prior-{j:02}.json.gz')['points'][v['j']]
        w = pt['windows'][v['k']]
        tick = w['ticks'][0]
        q, prev, r = map(np.array, (tick['q'], w['pre'][-1]['q'], tick['ref']))
        delta = policy(agent, tick['x'], q, prev, r)
        args = (agent.m.actor.gain, q, prev, r, agent.m.limits[0])
        T.cache._Cut(state, flag, args).restore(arena)
        prior = H.drive(agent.m, w['pre'][-1:]+w['ticks'], 1, pt['actions'][w['t']:])
        y, trace = score(sim, args, prior, delta, compiled)
        assert y[:2] == [v['awards'][0], v['awards'][2]]
        note = dict(i=i, awards=y, agreement=y[0] == v['paid'])
        if i in witnesses:
            path = ROOT/f'case-{i:03}.json.gz'
            assert _hash(path) == witnesses[i]['digest']
            data = _read(path)
            np.testing.assert_allclose(delta, data['delta'], rtol=0, atol=1e-10)
            actual = np.array([r['q'][:5] for r in data['history'][:7]])
            note.update(live=witnesses[i]['live'], error=float(abs(trace-actual).max()))
        rows.append(note)
    assert len(rows) == 44
    return rows


def count(rows):
    y = np.array([r['awards'] for r in rows if r.get('agreement', True)])
    return dict(count=len(y), legal=y.sum(0).tolist(), saved=(~y[:, :1] & y).sum(0).tolist(),
                lost=(y[:, :1] & ~y).sum(0).tolist())


def run():
    t = process_time()
    arena = P.F.referee()
    compiled = compiler()
    agent = T.controller()
    with H.U.Y.course(arena), H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(arena, 1)
        a = practice(agent, arena, sim, compiled)
        b = transfer(agent, arena, sim, compiled)
    changed = [r for r in b if 'live' in r]
    stats = dict(practice=count(a), transfer=count(b), witnesses=changed)
    print(stats, flush=True)
    files = [Path(__file__), Path(C.__file__), Path(C.L.F.__file__), C.L.F.CPP,
             Path(P.T.__file__), ROOT/'summary.json', ROOT/'saturation.json',
             T.POLICY, T.ROOT/'summary.json', L.PLAN]
    _write(ROOT/'rates.json', dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
              practice=a, transfer=b, stats=stats, cpu=process_time()-t))


if __name__ == '__main__':
    run()
