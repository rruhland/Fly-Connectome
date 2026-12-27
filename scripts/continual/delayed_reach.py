"""CL1656. When can a later lift still be changed? Offline diagnostics only."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import flight_exchange as exchange, gap_transfer as src, sliding_impact as fork
from .motion_alternative import cpu_time
from .paired_lift_prefix import pins

ROOT = Path('artifacts/cl1656_late_authority')
LOCK = '55214273c4c81345d6d9027aec264114cf17e6333b18c024700bbf4c8d5b96a6'
BATCH, ROUNDS, KEEP = 96, 12, 10
SLOTS = 16
RAISE = np.sqrt(2 * 9.81 * .045)


@contextmanager
def observe():
    """Negative time denotes a disk miss. Second half stores launch diagnostics."""
    source = fork.source()
    replacements = {
        'Mode modes[]=': 'limit/=2; Mode modes[]=',
        'if(r>.076) return count;': '''if(r>.076){
                    if(count<limit){
                        auto miss=hits+5*count;
                        miss[2]=r; miss[3]=-(s.at+j+f)/30; miss[4]=p[2];
                    }
                    return count;
                }''',
        'v=v-n*((1+s.elastic)*approach);':
            'double incoming=v[2]; v=v-n*((1+s.elastic)*approach);',
        'auto hit=hits+5*count++;': '''auto meta=hits+5*(count+limit);
                    meta[0]=incoming; meta[1]=v[0]; meta[2]=v[1]; meta[3]=v[2]; meta[4]=n[2];
                    auto hit=hits+5*count++;''',
    }
    for old, new in replacements.items():
        assert source.count(old) == 1
        source = source.replace(old, new)
    with patch.object(fork, 'source', lambda: source), fork.runtime() as instrument:
        yield lambda p, u: instrument(p, u, limit=2*SLOTS)


def capture(g):
    """CL1557 prehistory reconstruction on the actual new installation."""
    with patch.object(exchange.active, 'path', lambda *_: src.path(g, 'carry')), \
            patch.object(exchange.active, 'condition', lambda *_: src.condition(g, 'carry', [])):
        cases = exchange.capture(g, 'constant', 'carry')
    raw = json.loads(gzip.decompress(src.path(g, 'carry').read_bytes()))[:-1]
    for r, t in zip(cases, raw, strict=True):
        assert r['seed'] == t['seed'] and t['level'] == r['params'][109]
        trace = t['trace'][16:]
        assert [v['i'] for v in trace] == list(range(1, 1+len(trace)))
        r['deadline'] = (r['stop']+r['params'][107])/30
        r['outgoing'] = [h['outgoing'] for h in t['contacts']]
        r['reload'] = next((i for i, v in enumerate(trace) if v.get('renewed')), None)
        r['accel'] = [4 if v.get('renewed') or v['choice'] and v['choice']['period'] is not None
                      else 7 for v in trace]
        r['caps'] = [4 if v.get('visionBound') and v['visionBound']['age'] > .120-1/30
                     else 8 for v in trace]
        r['tape'] = np.asarray(r['tape'])
    return cases


def first_read(r, time):
    return int(np.ceil(time * 30 - r['params'][107] - 1.e-8))


def cuts(r):
    start, end = r['start'], r['stop']
    if start is None:
        return {}
    labels = dict(start=start, one=first_read(r, r['expected'][0][3]))
    if len(r['expected']) >= 2:
        i = first_read(r, r['expected'][1][3])
        for k in (-4, -2, -1, 0, 1, 2, 3, 4):
            labels[f'two{k:+d}'] = i+k
    if r['reload'] is not None:
        labels['renewal'] = r['reload']
    return {key: min(end, max(start, i)) for key, i in labels.items()}


def room(x):
    return np.minimum(x, (x+4)//2)


def project(r, cut, want):
    """Project each query sequentially onto permitted integer rates."""
    base, stop = r['tape'], r['stop']
    origin = base[0, 1:4]
    lo, hi = np.maximum(-34, origin-34), np.minimum(34, origin+34)
    u = np.broadcast_to(base, (len(want), *base.shape)).copy()
    pos = u[:, cut-1, 1:4]
    rate = pos-u[:, cut-2, 1:4]
    demands = np.rint(want).astype(int)
    for t in range(cut, stop):
        cap, a = r['caps'][t], r['accel'][t]
        low = np.maximum(np.maximum(rate-a, -cap), -room(pos-lo))
        high = np.minimum(np.minimum(rate+a, cap), room(hi-pos))
        rate = np.clip(demands[:, t], low, high)
        pos = pos + rate
        u[:, t, 1:4] = pos
    u[:, stop:, 1:4] = pos[:, None, :]
    return u


def check(r, cut, tape):
    """Independent direct feasibility checks, including one further braking write."""
    base, stop = r['tape'], r['stop']
    assert np.array_equal(tape[:cut], base[:cut])
    assert np.array_equal(tape[:, ::4], base[:, ::4])
    assert np.all(tape[stop:] == tape[stop-1])
    assert np.array_equal(tape, np.rint(tape))
    assert np.max(abs(tape)) <= 34 and np.max(abs(tape-base[0])) <= 34
    assert r['start'] >= 2
    v = np.diff(tape[:, 1:4], axis=0, prepend=tape[:1, 1:4])
    a = np.diff(v, axis=0, prepend=v[:1])
    sl = slice(r['start'], stop)
    assert np.all(abs(v[sl]) <= np.array(r['caps'])[sl, None])
    assert np.all(abs(a[sl]) <= np.array(r['accel'])[sl, None])
    brake = tape[sl, 1:4] + np.sign(v[sl])*np.maximum(0, abs(v[sl])-4)
    assert np.max(abs(brake)) <= 34 and np.max(abs(brake-base[0, 1:4])) <= 34


def score(h, end):
    """Streak primary, then closeness at the first miss or shortfall."""
    h = h[:, :SLOTS]
    active = (h[:, :, 3] > 0) & (h[:, :, 3] < end)
    powered = active & (h[:, :, 0] > .05) & (h[:, :, 1] >= .045)
    n = np.cumprod(powered[:, 1:], axis=1).sum(axis=1)
    j = n+1
    assert j.max() < SLOTS
    i = np.arange(len(h))
    v, z, radius, time, _ = h[i, j].T
    contact = .45 + .40*np.minimum(1., z/.045) + .09*np.clip(v/.05, 0, 1)
    miss = .35*np.exp(-np.maximum(0, radius-.076)/.05)*np.exp(-np.maximum(0, abs(time)-end)/.15)
    quality = np.where(time == 0, 0., np.where(active[i, j], contact, miss))
    return n, n + quality + .04*np.clip(1.-h[i, n, 2]/.076, 0, 1)


def propose(r, rng, elite, cut):
    """Smoothed common modes plus independent changes. Preserve all parents."""
    _, length, _ = elite.shape
    base = np.diff(elite[:, :, 1:4], axis=1, prepend=elite[:, :1, 1:4])
    d = base[rng.integers(len(base), size=BATCH)].astype(float)
    t = np.arange(length)[None, :, None]
    first = rng.integers(cut, r['stop'], (BATCH, 1, 1))
    mask = (t >= first) & (t < first+rng.integers(1, 13, first.shape))
    mask[::3] = True
    noise = rng.normal(size=(BATCH, length+4, 4))
    smooth = sum(noise[:, k:k+length] for k in range(5)) / np.sqrt(5.)
    amp = rng.choice([1., 2., 4., 8.], size=first.shape)
    d += mask*amp*(smooth[:, :, :3]+smooth[:, :, 3:])
    # Include coordinated reversals covering the available pitch range.
    n = min(14, r['stop']-cut)
    d[-n:] = np.where(t < cut+np.arange(n)[:, None, None], 8., -8.)
    d[-2*n:-n] = -d[-n:]
    d[:len(elite)] = base
    return project(r, cut, d)


def search(instrument, r):
    elite = r['tape'][None]
    answer = {}
    for cut in sorted(set(cuts(r).values()), reverse=True):
        rng = np.random.default_rng([1656, r['seed'], cut])
        if cut < r['stop']:
            for _ in range(ROUNDS):
                u = propose(r, rng, elite, cut)
                h = instrument(r['params'], u)
                _, f = score(h, r['deadline'])
                order = np.argsort(-f, kind='stable')
                _, first = np.unique(f[order], return_index=True)
                elite = u[order[np.sort(first)[:KEEP]]]
        check(r, cut, elite[0])
        answer[cut] = elite[0]
    return answer


def describe(h, n, e):
    contacts = []
    miss = None
    for hit, meta in zip(h[:SLOTS], h[SLOTS:], strict=True):
        if hit[3] < 0:
            miss = dict(time=-hit[3], radius=hit[2], z=hit[4])
        if hit[3] <= 0:
            break
        speed, rise, radius, time, z = hit
        contacts.append(dict(time=time, speed=speed, rise=rise, radius=radius, z=z, incomingZ=meta[0],
                             outgoing=meta[1:4].tolist(), normalZ=meta[4], flatDeficit=(RAISE-meta[3])/(1+e)))
    return dict(n=int(n), contacts=contacts, miss=miss)


def evaluate(sim, observe, r):
    branches = search(observe, r)
    base = r['tape']
    u = np.stack([base, *branches.values()])
    p = r['params']
    h = observe(p, u)
    plain = sim(p, u)
    native = h[:, :SLOTS]
    np.testing.assert_array_equal(plain, np.where(native[:, :, 3:4] < 0, 0., native))
    actual = plain[0, plain[0, :, 3] > 0]
    expected = np.asarray(r['expected']).reshape(-1, 5)
    np.testing.assert_allclose(actual, expected, atol=1.e-7, rtol=0)
    np.testing.assert_allclose(h[0, SLOTS:SLOTS+len(actual), 1:4], r['outgoing'], atol=1.e-7, rtol=0)
    n, _ = score(h, r['deadline'])
    assert np.all(np.diff(n) >= 0)
    facts = [describe(a, b, p[109]) for a, b in zip(h, n, strict=True)]
    for i, (cut, tape) in enumerate(branches.items(), start=1):
        prefix = np.flatnonzero((plain[0, :, 3] > 0) & (plain[0, :, 3] <= (p[107]+cut)/30 + 1.e-10))
        np.testing.assert_array_equal(np.delete(plain[0, prefix], 1, axis=1),
                                      np.delete(plain[i, prefix], 1, axis=1))
        np.testing.assert_array_equal(h[0, SLOTS+prefix], h[i, SLOTS+prefix])
        facts[i].update(cut=cut, pitch=tape[cut:r['stop'], 1:4].tolist())
    return dict(seed=r['seed'], e=p[109], start=r['start'], stop=r['stop'], deadline=r['deadline'],
                cuts=cuts(r), actual=facts[0], branches=facts[1:], measuredError=r['measured'],
                error=float(abs(actual-expected).max()), params=p, tape=base.tolist(),
                caps=r['caps'], accel=r['accel'])


def main():
    protocol = ROOT/'PROTOCOL.md'
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    files = [protocol, Path(__file__), fork.sim.FIT, fork.sim.CPP, fork.sim.CPP.with_suffix('.cjs'),
             fork.sim.base.SCRIPT, fork.CONTACT,
             *(Path(m.__file__) for m in (src, exchange, fork, fork.sim, fork.sim.reach, fork.sim.base,
                                           exchange.body, exchange.store))]
    for g in range(4):
        receipt = src.ROOT/f'cost-carry-{g}.json'
        known = json.loads(receipt.read_text())['pins']
        assert pins(map(Path, known)) == known
        files.extend([receipt, *map(Path, known)])
    rows = []
    with fork.runtime() as sim, observe() as read:
        for g in range(4):
            for r in capture(g):
                case = evaluate(sim, read, r)
                rows.append(case)
                print(r['seed'], case['e'], case['actual']['n'], [(a['cut'], a['n']) for a in case['branches']],
                      round(cpu_time(), 2), flush=True)
    result = dict(rows=rows, batch=BATCH, rounds=ROUNDS, keep=KEEP, pins=pins(files), cpu=cpu_time())
    with (ROOT/'results.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(result, allow_nan=False, separators=(',', ':')).encode(), mtime=0))


if __name__ == '__main__':
    main()
