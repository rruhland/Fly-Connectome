"""CL1735. Local retiming of the current rate response, using public evidence."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from . import delay_readout as base, readiness_margin as recent
from .delay_readout import run, fit, motor, src, motion, timing, ref

ROOT = Path('artifacts/cl1735_local_timing')
EARLY = [7., 4., 1.]
LATE = [3., 0., -3., -6., -9., -12.]
WIDTH = len(EARLY)+2*len(LATE)
SHIFT = 1.5
MODES = ('prior', 'learn', 'reverse', 'start', 'unsigned')


def field(e, weights):
    """Three rates conditioned on today's image evidence and current actuator."""
    x = fit.baseline(e)
    h = np.array([t['choice']['originalH'] for t in e['frames']])
    z = np.zeros((len(h), WIDTH))
    if not len(h):
        return x, z, np.zeros((2, 0, 2, 3))
    k = e['cut']-e['r']['start']
    lively = bool(k < len(h) and e['ratio'] > .71)
    j = len(EARLY)+len(LATE)*lively
    basis = base.practice.grid.prior.basis
    z[:k, :len(EARLY)] = basis(h[:k], EARLY)
    z[k:, j:j+len(LATE)] = basis(h[k:], LATE)
    a, b = fit.prior.repertoire()
    adjacent = []
    for delta in (-SHIFT, SHIFT):
        y = np.zeros((len(h), 2, 3))
        extra = np.r_[basis(h[:k]+delta, fit.prior.EARLY)@a[20],
                      basis(h[k:]+delta, fit.prior.LATE)@b[95 if lively else 0]]
        for i, t in enumerate(e['frames']):
            o = t['opening']
            speed = o['rise']/o['ratio']
            ratio = t['choice']['ratio']
            def rate(body):
                return run.fit.input_vector(h[i]+delta, speed, [body]*3, ratio, e['origin'],
                                            i >= k)@weights
            raw = rate(.45)
            y[i, 0] = raw+extra[i]-x[i, 2::11]
            y[i, 1] = rate(.77)-raw-x[i, 3::11]
        adjacent.append(y)
    return x, z, np.stack(adjacent)


def strength(s):
    return np.stack((np.maximum(-s, 0), np.maximum(s, 0)), axis=-1)


def readout(signal, initial, w):
    pooled = [.5*abs(signal)]*2
    condition = np.array([[0., 0.], strength(signal), strength(-signal), strength(initial), pooled])
    return condition@w


def rates(context, weights):
    x, z, changes = context
    out = np.broadcast_to(x, (len(weights), *x.shape)).copy()
    u = np.tanh(weights@z.T)
    diff = np.maximum(-u, 0)[:, :, None, None]*changes[0]+np.maximum(u, 0)[:, :, None, None]*changes[1]
    out[:, :, 2::11] += diff[:, :, 0]
    out[:, :, 3::11] += diff[:, :, 1]
    return out


def value(h, end):
    n = run.fit.prev.count(h, end)
    hi = run.fit.prev.count(h, end, 50)
    v, r, d, t = np.moveaxis(h[:, 1:4, :4], -1, 0)
    valid = (t > 0) & (t < end)
    power = np.clip(np.minimum((v-.05)/.075, (r-.045)/.018), -1, 1)
    room = np.clip((.076-d)/.032, -1, 1)
    partial = np.where(valid, .7*power+.3*room, -1.)
    return (n+.85*hi+1.2*(n > 0)+.45*(n >= 2)
            +.48*(partial*(n[:, None] >= np.arange(3))).sum(1))


def evaluate(play, simulate, batch, w):
    benefits = []
    for history in batch:
        bank = run.start(len(w))
        for e, p, context, signal in history:
            x = rates(context, strength(signal)@w)
            u, q = play(p, e, x, bank)
            motor.check_commands(e, u)
            y = np.stack([value(simulate(timing.desynchronize(p, t), u, e['setup']), e['deadline'])
                          for t in (0, -6, 6)])
            d = y-y[:, :1]
            net = d+.5*np.minimum(d, 0.)
            loss = motion.motion(e, q, u)[0]
            v = .25*net[0]+.36*net.mean(0)+.39*(y.min(0)-y[:, 0].min())-.60*loss
            benefits.append(v-v[0])
    return np.mean(benefits, 0)-.007*np.mean(w*w, axis=(1, 2))


def sources():
    return [*base.sources(), Path(base.__file__), Path(__file__), ROOT/'PROTOCOL.md',
            Path(base.film.__file__), Path(fit.prior.__file__)]


def model():
    return np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])


def practice():
    files = sources()
    dep = model()
    batch = [[(e, p, field(e, dep), s) for e, p, x, z, s in h if len(x)]
             for g, a, h in base.episodes(files, False)]
    log = []
    rng = np.random.default_rng(173500)
    center = best = prior = np.zeros((2, WIDTH))
    spread = np.full_like(center, .57)
    with fit.runtime() as (play, sim):
        for i in range(16):
            d = spread*rng.normal(size=(32, *center.shape))
            w = np.concatenate(([prior, best, center], center+d, center-d))
            v = evaluate(play, sim, batch, w)
            assert np.isfinite(v).all() and v[0] == 0
            elite = np.argsort(-v, kind='stable')[:9]
            best = w[elite[0]]
            center = .24*center+.76*w[elite].mean(0)
            spread = np.maximum(.06, .4*spread+.6*w[elite].std(0))
            log.append(dict(value=float(v.max()), w=best.tolist()))
            print(i, v.max(), ref.job.cpu(), flush=True)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(weights=best.tolist(), centers=[EARLY, LATE], shift=SHIFT, log=log,
                       pins=src.pins(files), cpu=ref.job.cpu()), f, allow_nan=False)
        f.write('\n')


def current(files):
    archive = recent.ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(archive.read_bytes()))
    assert src.pins(list(map(Path, data['pins']))) == data['pins']
    files.extend([archive, Path(recent.__file__), Path(recent.roster.__file__)])
    constants = base.acquire.learned()
    w = model()
    for k in ('prior', 'adapt'):
        for g in range(4):
            path = recent.roster.path(g, k)
            files.append(path)
            history = []
            for j, row in enumerate(recent.score.read(path)[:-1]):
                film = data['rows'][6*g+j][k]['film']
                assert film['seed'] == row['seed']
                e = base.film.example(film, row, 'recent', w)
                p = np.array(film['params'])
                e.update(p=[p], setup=fit.law.calibration('constant', p[109], 2., 0.))
                history.append(base.case(e, row, None, j, constants))
            yield k, g, -1, history


def save(play, sim, hist, w, dep, g, a):
    bank = run.start(len(MODES))
    for j, (e, p, x, z, s) in enumerate(hist):
        times = readout(s, hist[0][-1], w)
        u, q = play(p, e, rates(field(e, dep), times), bank)
        motor.check_commands(e, u)
        if a < 0:
            np.testing.assert_array_equal(u[0], e['tape'])
        if not j:
            np.testing.assert_array_equal(u[1], u[3])
        y = [sim(timing.desynchronize(p, t), u, e['setup']) for t in range(-6, 7)]
        counts = [np.stack([run.fit.prev.count(h, e['deadline'], mm) for h in y]) for mm in (45, 50)]
        n, high = counts
        if a < 0:
            actual = y[6][0]
            np.testing.assert_allclose(actual[actual[:, 3] > 0, :5],
                                       np.array(e['r']['expected']).reshape(-1, 5), atol=1e-7, rtol=0)
        turn, issue, tail = (motion.motion(e, q, u)[1:] if len(x) else [np.zeros(len(MODES))]*3)
        yield dict(seed=e['r']['seed'], offer=j, group=g, arm=a, level=p[109], delay=s,
                   hits=n[6].tolist(), high=high[6].tolist(), floor=n.min(0).tolist(),
                   strong=high.min(0).tolist(), first=(n[6] > 0).astype(int).tolist(),
                   turns=turn.tolist(), issued=issue.tolist(), tail=tail.tolist(),
                   changed=(u != u[:1]).any((1, 2)).tolist(), pitch=u[:, :, 1:4].astype(int).tolist(),
                   times=n.tolist())


def test():
    files = [*sources(), ROOT/'fit.json', base.ROOT/'results.json.gz']
    fitdata = json.loads(files[-2].read_bytes())
    assert src.pins(list(map(Path, fitdata['pins']))) == fitdata['pins']
    old = json.loads(gzip.decompress(files[-1].read_bytes()))['data']
    dep, w = model(), np.array(fitdata['weights'])
    out = dict(original=[], switch=[], prior=[], adapt=[])
    with fit.runtime() as (play, sim):
        for g, a, h in base.episodes(files, True):
            key = 'original' if a < 0 else 'switch'
            for r in save(play, sim, h, w, dep, g, a):
                test = old[key][len(out[key])]
                assert r['seed'] == test['seed']
                for k in ('hits', 'high', 'pitch'):
                    assert r[k][0] == test[k][0]
                out[key].append(r)
        for k, g, a, h in current(files):
            out[k].extend(save(play, sim, h, w, dep, g, a))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(data=out, modes=MODES, cpu=ref.job.cpu(),
                          pins=src.pins(files)), allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    {'fit': practice, 'test': test}[sys.argv[1]]()
