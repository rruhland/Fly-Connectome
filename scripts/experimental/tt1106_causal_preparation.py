"""Rescore early preparation with raw commands, changed body and refreshed finish."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1105_replay_physics as V
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1106_causal_preparation')
PLAN = ROOT/'protocol.json'
P, T, J, C = V.P, V.T, V.J, V.C
Y, L = J.L.Y, J.L


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), Path(V.__file__), V.PLAN, V.ROOT/'summary.json',
             Path(Y.__file__), Path(J.__file__), Path(L.__file__), Path(Y.J.G.__file__),
             Path(Y.J.C.__file__), L.PLAN, L.ROOT/'summary.json', T.POLICY, T.ROOT/'summary.json']
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        method='Reconstruct TT934 raw joint drives before clipping. Replay TT1047 '
        'on all 45 practice cases and TT1048 on the 44 onset-triggered TT969 cases. '
        'Apply rate saturation before the six early edits and again after. Preserve '
        'ongoing table contact and substep clipping via TT1105. Feed the resulting '
        'joint history into the same TT934 movement to recompute its body-dependent '
        'finish. Compare fixed and refreshed tails, keeping the original historical '
        'optical observations for both. Compare predicted pre-contact body states and '
        'awards to all four live TT1049 movements, where outcomes are known. '
        'Test position alone and full state as earlier controls. Historical only.',
        gate='Require all original awards, all four live awards and precontact '
        'angles within 1e-7 rad on those witnesses. Report the earlier TT1048 '
        'transfer gate for position and velocity without changing the rule.'))


@lru_cache(maxsize=2)
def compiler(touch):
    """Maintain actual command order, and hold after the motor runs out of drive."""
    f = C.L.F
    before = 'reference[j] = std::clamp(reference[j] + params[15+j]'
    assert f.FEEDBACK.count(before) == 1
    adjust = ('if (t < 6) u = std::clamp(u,-.8,.8) + params[95+t*5+j];\n'
              '                        if (t >= params[125]) u = 0.;\n                        ')
    with patch.object(f, 'FEEDBACK', f.FEEDBACK.replace(before, adjust+before)):
        return V.compiled.__wrapped__(True) if touch else J.compiled.__wrapped__()


def trial(sim, args, d, hand, changes, touch):
    n = len(d)
    trace = np.full((n, 120, 17), np.nan)
    call = sim.trajectories
    def wrapper(buf, *a, **kwargs):
        free = buf.reshape(n, -1)[:, 6*C.N+95:6*C.N+126]
        assert not free.any()
        free[:, :30] = changes.reshape(n, 30)
        free[:, 30] = hand
        return call(buf, *a, traces=trace, **kwargs)
    op = compiler(touch)
    with patch.object(C, 'compiled', lambda: op), patch.object(sim, 'trajectories', wrapper):
        y = P.T.measure(sim, args, d)['legal']
    return y, trace[:, :32]


def raw(m, mem, w, tape, history=None):
    """Read one trajectory using only the supplied optical and body history."""
    m.pre = w['pre']
    move = Y.Select(m, mem)
    prev = np.asarray(m.pre[-1]['q'])
    d = np.zeros((32, 5))
    final = 0
    original = type(m.actor).act
    observed = []

    def capture(self, mode, value, *args):
        assert mode == 'optical'
        observed.append(np.array(value))
        return original(self, mode, value, *args)

    with patch.object(type(m.actor), 'act', capture):
        for j, tick in enumerate(w['ticks'][:32]):
            x, q, ref = tick['x'], np.array(tick['q']), np.array(tick['ref'])
            if history is not None:
                if not np.isfinite(history[j, 6:11]).all():
                    break
                q[:5] = history[j, 6:11]
                if j:
                    ref[:5] = history[j-1, 11:16]
            observed.clear()
            u = move.step(j, x, q, prev, ref, m.limits)
            if history is None:
                assert u.tolist() == tape[j]
            if not observed:
                assert not np.any(u)
                break
            assert len(observed) == 1
            d[j] = observed[0]
            final += 1
            prev = q
    return d, final


def memory(game, j, k):
    mem = Y.G.Memory('carry', game['start'])
    for n, p in enumerate(game['points'][:j+1]):
        for c in p['credit'][:k if n == j else None]:
            mem.update(c['eligibility'], c['legal'])
    return mem


def matching():
    for b in _read(P.PLAN)['jobs']:
        g = _read(Path(b['file']))
        for k in b['legs']:
            yield 'practice', memory(g, b['point'], k)
    for f in _read(T.PLAN)['sources']:
        g = _read(Path(f))
        for j, pt in enumerate(g['points']):
            for k in range(len(pt['windows'])):
                yield 'transfer', memory(g, j, k)


def sample(m, agent, mem, sim, args, pt, leg):
    w = pt['windows'][leg]
    touch = V.table_contact(pt['events'], w['t'])
    start = w['ticks'][0]
    tape = pt['actions'][w['t']:]
    d, hand = raw(m, mem, w, tape)
    body = T.E.Body.body(*args[1:4])
    target = agent.bank.predict(start['x'], body)
    state, rates = agent.base(start['x'], body)
    edits = np.array([np.zeros((6, 5))]+[agent.edit((target-state)[:n], rates) for n in (5, 10, 15)])
    old, trace = trial(sim, args, np.repeat(d[None], 4, axis=0), hand, edits, touch)
    variants, hands = zip(*(raw(m, mem, w, tape, h) for h in trace), strict=True)
    new, actual = trial(sim, args, np.stack(variants), np.asarray(hands), edits, touch)
    np.testing.assert_allclose(actual[:, :7, 6:11], trace[:, :7, 6:11], atol=1e-10, rtol=0.)
    assert old[0] == new[0] == pt['credit'][leg]['legal']
    return old, new, actual[2]


def summary(group, k):
    y = np.array([v[k] for v in group])
    op = np.array([v['opening'] for v in group])
    return dict(n=len(y), wins=y.sum(0).tolist(), saved=(~y[:, :1] & y).sum(0).tolist(),
                lost=(y[:, :1] & ~y).sum(0).tolist(), open_loss=(y[:, :1] & ~y & op[:, None]).sum(0).tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    t = process_time()
    arena = P.F.referee()
    active, agent, m = T.trigger(), T.controller(), Y.motor('early')
    witnesses = {v['row']:v for v in _read(L.ROOT/'summary.json')['rows']}
    rows = dict(practice=[], transfer=[])
    checks = []
    with Y.course(arena), V.H.S.C.NEAR.local.partner.enabled([]):
        sim = V.H.A.L.F.native.Rollout(arena, 1)
        inputs = matching()
        for tag, i, pt, k, off, args in V.cases(arena):
            if off:
                continue
            group, mem = next(inputs)
            assert group == ('practice' if tag == 'TT957+0' else 'transfer')
            w = pt['windows'][k]
            if group == 'transfer' and not active(w['ticks'][0]['x']):
                continue
            old, new, trace = sample(m, agent, mem, sim, args, pt, k)
            rows[group].append(dict(i=i, launch=pt['card']['id'], leg=k, opening=not (k+pt['opening_count']),
                                    fixed=old.tolist(), refreshed=new.tolist()))
            if group == 'transfer' and i in witnesses:
                path = L.ROOT/f'case-{i:03}.json.gz'
                assert _hash(path) == witnesses[i]['digest']
                z = _read(path)
                end = z['verified']['hit']-w['t']
                q = np.array([r['q'][:5] for r in z['history'][:end]])
                checks.append(dict(i=i, live=z['verified']['legal'], fixed=bool(old[2]), refreshed=bool(new[2]),
                                   error=float(abs(trace[:end, 6:11]-q).max())))
        assert next(inputs, None) is None
    assert [len(v) for v in rows.values()] == [45, 44]
    verified = len(checks) == 4 and all(r['live'] == r['refreshed'] and r['error'] < 1e-7 for r in checks)
    stats = {g:{k:summary(v, k) for k in ('fixed', 'refreshed')} for g, v in rows.items()}
    r = stats['transfer']['refreshed']
    gate = (r['saved'][2]-r['lost'][2] >= 3 and r['lost'][2] <= 2 and
            not r['open_loss'][2] and r['wins'][2] > r['wins'][1])
    print(stats, checks, verified, gate, flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), stats=stats, rows=rows, checks=checks,
          verified=verified, gate=gate, cpu=process_time()-t))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('actions', nargs='+', choices=('design', 'run'))
    for action in parser.parse_args().actions:
        globals()[action]()
