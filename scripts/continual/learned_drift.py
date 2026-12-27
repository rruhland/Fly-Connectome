"""CL1722. Learn early pitch effort from remembered camera drift."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from . import delay_readout as base
from .delay_readout import fit, run, motion, motor, ref, timing, src

ROOT = Path('artifacts/cl1722_learned_drift')
CENTERS = [8., 5., 2., -1.]
ROLES = ('prior', 'full', 'fresh', 'reverse', 'memory')
N, ROUNDS = 64, 16


def trace(frames):
    """Current vision only, in order. Missing observations cannot reset memory."""
    first = None
    score = None
    values = []
    for f in frames:
        for p in f['obs']['samples']:
            if not p:
                continue
            if first is None:
                if p['vz'] > 0:
                    first = p
                continue
            dt = p['t']-first['t']
            if .020 <= dt <= .112:
                score = float(np.tanh(10*(p['y']-first['y'])/dt))
        values.append(score or 0.)
    return np.array(values), score


def update(old, score):
    return old if score is None else .5*(old+score)


def design(e, old):
    frames = e['frames']
    h = [f['choice']['originalH'] for f in frames]
    now, score = trace(frames)
    basis = base.practice.grid.prior.basis(h, CENTERS) if h else np.zeros((0, len(CENTERS)))
    z = np.column_stack((old*basis, now[:, None]*basis))
    return z, update(old, score)


def batch(files):
    for k in base.film.PANELS:
        for h in base.film.histories(files, k):
            yield [(e, e['p'][0], fit.baseline(e)) for e in h]
    for g, a, cases in base.episodes(files, False):
        yield [(e, p, x) for e, p, x, *_ in cases]


def prepare(hist):
    old = 0.
    for e, p, x in hist:
        z, old = design(e, old)
        if len(x):
            yield e, p, x, z


def score(y, end):
    n = run.fit.prev.count(y, end)
    high = run.fit.prev.count(y, end, 50)
    # Include the terminal distance on a miss. No credit for no crossing.
    r = y[:, 2, 2]
    margin = np.where((r > 0) | (y[:, 2, 3] > 0), np.clip(1-r/.076, -1, 1), -1)
    return n+1.35*(n >= 1)+.55*high+.34*(n >= 2)+.38*(n >= 1)*margin


def evaluate(play, sim, data, w):
    out = []
    for hist in data:
        memory = run.start(len(w))
        for e, p, x, z in hist:
            u, q = play(p, e, fit.rates(x, z, w), memory)
            motor.check_commands(e, u)
            y = np.stack([score(sim(timing.desynchronize(p, t), u, e['setup']), e['deadline'])
                          for t in (0, -6, 6)])
            d = y-y[:, :1]
            value = d+.48*d.clip(max=0)
            cost = motion.motion(e, q, u)[0]
            v = .52*value.mean(0)+.23*value[0]+.25*(y.min(0)-y[:, 0].min())-.60*cost
            out.append(v-v[0])
    return np.mean(out, axis=0)-.00038*np.mean(w*w, axis=(1, 2))


def sources():
    return [*base.sources(), Path(base.__file__), Path(__file__), ROOT/'PROTOCOL.md',
            Path(base.film.__file__)]


def learn():
    files = sources()
    data = [list(prepare(h)) for h in batch(files)]
    rng = np.random.default_rng(172200)
    log = []
    best = mean = zero = np.zeros((2*len(CENTERS), 3))
    spread = np.full_like(mean, 4.0)
    with fit.runtime() as (play, sim):
        for j in range(ROUNDS):
            d = (.64*rng.normal(size=(N//2, *mean.shape))+.78*rng.normal(
                 size=(N//2, len(mean), 1)))*spread
            w = np.concatenate(([zero, best, mean], mean+d, mean-d)).clip(-18, 18)
            value = evaluate(play, sim, data, w)
            elite = np.argsort(-value, kind='stable')[:8]
            best = w[elite[0]]
            assert value[0] == 0 and np.isfinite(value).all()
            log.append(dict(value=float(value.max()), w=best.tolist()))
            mean = .2*mean+.8*w[elite].mean(0)
            spread = np.maximum(.34, .44*spread+.56*w[elite].std(0))
            print(j, value.max(), ref.job.cpu(), flush=True)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(weights=best.tolist(), centers=CENTERS, log=log, cpu=ref.job.cpu(),
                       pins=src.pins(files)), f, allow_nan=False)
        f.write('\n')


def actors(w):
    m, c = np.split(w, 2)
    return np.stack([w*0, w, np.vstack((0*m, c)), np.vstack((-m, c)), np.vstack((m, 0*c))])


def compare(play, sim, cases, w, g, a):
    old = 0.
    memory = run.start(len(w))
    for j, (e, p, x, *_) in enumerate(cases):
        z, nxt = design(e, old)
        u, q = play(p, e, fit.rates(x, z, w), memory)
        motor.check_commands(e, u)
        if a == -1:
            np.testing.assert_array_equal(u[0], e['tape'])
        if j == 0:
            np.testing.assert_array_equal(u[1:4], np.repeat(u[1:2], 3, 0))
            np.testing.assert_array_equal(u[0], u[4])
        y = [sim(timing.desynchronize(p, t), u, e['setup']) for t in (0, -6, 6)]
        n, high = [run.fit.prev.count(y[0], e['deadline'], mm) for mm in (45, 50)]
        floor = np.minimum.reduce([run.fit.prev.count(o, e['deadline']) for o in y])
        turn, issue, tail = (motion.motion(e, q, u)[1:] if len(x) else [np.zeros(len(w))]*3)
        yield dict(seed=e['r']['seed'], offer=j, group=g, arm=a, level=p[109],
                   old=old, new=nxt, hits=n.tolist(), high=high.tolist(), floor=floor.tolist(),
                   turns=turn.tolist(), issued=issue.tolist(), tail=tail.tolist(),
                   changed=(u != u[:1]).any((1, 2)).tolist(), pitch=u[:, :, 1:4].astype(int).tolist())
        old = nxt


def test():
    files = [*sources(), ROOT/'fit.json', base.ROOT/'results.json.gz']
    model = json.loads(files[-2].read_bytes())
    assert src.pins(list(map(Path, model['pins']))) == model['pins']
    check = json.loads(gzip.decompress(files[-1].read_bytes()))['data']
    w = actors(np.array(model['weights']))
    data = {'original': [], 'switch': []}
    with fit.runtime() as (play, sim):
        for g, a, cases in base.episodes(files, True):
            key = 'switch' if a >= 0 else 'original'
            for r in compare(play, sim, cases, w, g, a):
                b = check[key][len(data[key])]
                assert b['seed'] == r['seed']
                for k in ('hits', 'high', 'floor', 'pitch'):
                    assert b[k][0] == r[k][0]
                data[key].append(r)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(data=data, modes=ROLES,
                          pins=src.pins(files), cpu=ref.job.cpu()), allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    {'fit': learn, 'test': test}[sys.argv[1]]()
