"""CL1666. Fixed tape and common-opening tests under spin and actuator ambiguity."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
from . import delayed_reach as past
from .delayed_reach import cpu_time, pins, src, fork

ROOT = Path('artifacts/cl1666_shared_departure')
HISTORY = past.ROOT/'results.json.gz'
LOCK = '2d7a5542538fe32b143c4b19f01004bdba95458f1ec83876f9c5e1652d932f8d'
TAGS = ('near', 'gentle', 'both')
ALL = ('carry', 'exact', *TAGS)
ROUNDS, FOLLOW, BATCH = 12, 9, 96


def plant(p, blend=0., recoil=0.):
    """Exchange lag shapes while retaining exact gain at each resting position."""
    x = np.asarray(p, float).copy()
    w = x[31:58].reshape(3, 9)
    f = w[:2].copy()
    w[:2] += blend*(f[::-1]*(f[:, -1:]/f[::-1, -1:])-f)
    w[:2, -1] = f[:, -1]
    # The existing shoulder wave triggers at a stop or reversal after >=4
    # counts and cannot retrigger within the same vibration window.
    wave = x[58:106].reshape(12, 4)
    envelope = np.interp(wave[:, 0]*.03, [0., 2., 5.], [0., 1., 0.])
    wave[:, 1] += recoil*x[106]*fork.sim.STEP*envelope
    return x


def spins(r, tag):
    v = r['params'][-4]
    if tag == 'near':
        return [v-3, v, v+3]
    if tag == 'gentle':
        return [-5., 0., 5.]
    if tag != 'both':
        raise ValueError(tag)
    return [-abs(v), 0., abs(v)]


def settings(r, tag):
    a = np.stack([plant(r['params'], b) for b in (0., .2)])
    p = np.tile(a, (3, 1))
    p[:, -4] = np.repeat(spins(r, tag), 2)
    return p


def contacts(h, end):
    """Consecutive scores starting at the second impact, through the third."""
    speed, rise, radius, time, _ = np.moveaxis(h[..., 1:3, :], -1, 0)
    present = (time > 0) & (time < end)
    ok = present & (speed > .05) & (rise >= .045)
    strict = present & (speed > .075) & (rise >= .050) & (radius <= .071) & (time <= end-1/30)
    return np.cumprod(ok, axis=-1).sum(-1), np.cumprod(strict, axis=-1).sum(-1)


def grade(h, end):
    """Lexicographic worst run, with clearance and near misses for selection."""
    runs, strict = contacts(h, end)
    speed, rise, radius, time, _ = np.moveaxis(h[..., 1:3, :], -1, 0)
    slack = np.minimum.reduce(((speed-.05)/.025, (rise-.045)/.005, (.076-radius)/.005, 30*(end-time)))
    miss = .32*np.exp(-np.maximum(0, radius-.076)/.05-10*np.maximum(0, abs(time)-end))
    close = .36+.42*np.exp(np.minimum(0, slack)/3)+.20*np.clip(slack/4, 0, 1)
    quality = np.where(time == 0, 0., np.where((time > 0) & (time < end), close, miss))
    k = runs.min(axis=0)
    front, rear = quality.transpose(2, 0, 1)
    goal = np.where(k == 0, front, rear)
    partial = .50*goal.min(0)+.20*goal.mean(0)+.10*runs.mean(0)/2+.10*front.min(0)
    margin = .40*(strict.min(0) == 2)+.4*quality.min((0, 2))+.15*quality.mean((0, 2))
    return k+np.where(k == 2, margin, partial)


def order(f, keep):
    ix = np.argsort(-f, kind='stable')
    _, first = np.unique(f[ix], return_index=True)
    return ix[np.sort(first)[:keep]]


def optimize(read, r, params, cut, seeds, split):
    """Common and conditional optima see exactly the same candidate population."""
    rng = np.random.default_rng([1666, r['seed'], cut])
    elite = seeds
    prefix = dict(r, tape=seeds[0])
    for _ in range(FOLLOW if split else ROUNDS):
        u = past.propose(prefix, rng, elite, cut)
        h = np.stack([read(p, u)[:, :3] for p in params])
        ids = order(grade(h, r['deadline']), 10).tolist()
        chosen = [ids[0]]
        # Retain some specialists as parents even in the common search.
        for i in range(0, 6, 2):
            local = order(grade(h[i:i+2], r['deadline']), 3)
            ids.extend(local.tolist())
            chosen.append(int(local[0]))
        elite = u[list(dict.fromkeys(ids))]
    selected = u[chosen if split else chosen[:1]]
    for tape in selected:
        past.check(r, r['start'], tape)
        assert np.array_equal(tape[:cut], seeds[0, :cut])
    return selected


def first_frame(trace, last):
    """Potential information only. The nominal frame needs a ball and a delivery."""
    for j, t in enumerate(trace):
        obs = t['obs']
        side = [s for s, b in obs['frames'] if b is not None]
        hand = [v['stamp'] for v in obs['hand'] if v and v['ball'] is not None]
        ready = [s for s in side+hand if last < s <= obs['now']+1.e-9]
        if ready:
            return j, min(ready)
    return None, None


def exact(r):
    a = r['branches'][-1]
    assert r['start'] == a['cut']
    u = r['tape'].copy()
    u[r['start']:r['stop'], 1:4] = a['pitch']
    u[r['stop']:] = u[r['stop']-1]
    return u


def pack(r, u):
    return u[r['start']:r['stop'], 1:4].tolist()


def unpack(r, positions):
    u = np.array(r['tape'])
    u[r['start']:r['stop'], 1:4] = positions
    u[r['stop']:] = u[r['stop']-1]
    return u


def read_cases():
    data = json.loads(gzip.decompress(HISTORY.read_bytes()))
    cases = {r['seed']: r for r in data['rows'] if r['start'] is not None}
    assert len(cases) == 22
    for r in cases.values():
        r['tape'] = np.array(r['tape'])
        assert np.all(r['tape'][:r['start']] == np.array(r['params'][110:115]))
    return cases


def summary(h, deadline):
    n, m = contacts(h, deadline)
    return [int(n.min()), int(m.min())]


def evaluate(read, r, trace):
    seeds = np.stack([r['tape'], exact(r)])
    options = dict(zip(ALL[:2], seeds, strict=True))
    grades = {}
    for tag in TAGS:
        params = settings(r, tag)
        x = optimize(read, r, params, r['start'], seeds, False)[0]
        options[tag] = x
        h = np.stack([read(p, np.stack([*seeds, x]))[:, :3] for p in params])
        grades[tag] = [summary(h[:, i], r['deadline']) for i in range(3)]
        for i in (0, 1):
            assert grades[tag][2][0] >= grades[tag][i][0]
    both = options['both']
    first = h[:, 2, 0, 3]
    assert first.min() > 0 and np.all(first == first[:2].tolist()*3)
    cue, stamp = first_frame(trace, float(first.max()))
    continuations = {}
    for name, wait in (('cue', 0), ('later', 2)):
        if cue is None or cue+wait >= r['stop']:
            continue
        cut = cue+wait
        assert (1+cut)/30 > first.max()
        u = optimize(read, r, params, cut, both[None], True)
        out = np.stack([read(p, u)[:, :3] for p in params])
        np.testing.assert_array_equal(out[:, :, 0, 3], np.repeat(first[:, None], 4, axis=1))
        branch = out[np.arange(6), 1+np.arange(6)//2]
        a = summary(out[:, 0], r['deadline'])
        b = summary(branch, r['deadline'])
        assert b[0] >= a[0] >= grades['both'][2][0]
        continuations[name] = dict(cut=cut, pitch=[pack(r, v) for v in u], common=a, split=b)
    return dict(seed=r['seed'], e=r['e'], start=r['start'], stop=r['stop'], cue=cue, stamp=stamp,
                lastFirst=float(first.max()), grades=grades, branches=continuations,
                pitch={name: pack(r, u) for name, u in options.items()})


def main():
    protocol = ROOT/'PROTOCOL.md'
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK and past.BATCH == BATCH
    files = [protocol, HISTORY, Path(__file__), Path(past.__file__), Path(fork.__file__), fork.sim.CPP,
             fork.CONTACT, *(src.path(g, 'carry') for g in range(4))]
    cases = read_cases()
    data = {r['seed']: r['trace'][16:] for g in range(4) for r in
            json.loads(gzip.decompress(src.path(g, 'carry').read_bytes()))[:-1]}
    records = []
    with past.observe() as read:
        for r in cases.values():
            item = evaluate(read, r, data[r['seed']])
            records.append(item)
            outcomes = [pair[-1] for pair in item['grades'].values()]
            print(r['seed'], r['e'], outcomes, [x['split'] for x in item['branches'].values()],
                  round(cpu_time(), 2), flush=True)
    result = dict(rows=records, pins=pins(files), rounds=ROUNDS, follow=FOLLOW, batch=BATCH, cpu=cpu_time())
    with (ROOT/'search.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
