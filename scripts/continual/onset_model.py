"""CL912. Explain a motor response relative to the movement that elicited it."""
from pathlib import Path
from time import process_time
import numpy as np

from . import travel_calibration_score as trial
from .travel_calibration import ROOT as DATA, worker, digest, load

ROOT = Path('artifacts/cl912_onset_model')
COUNT = 2*np.pi/4096


def design(u):
    a = np.asarray(u)/.02
    return np.concatenate((np.ones((*a.shape[:-1], 1)), a, a*abs(a)), axis=-1)


def displacement(q, rounding):
    x = np.asarray(q)[..., :3, :]
    if rounding:
        x = COUNT*np.rint(x/COUNT)
    return (x[..., 1:, :]-x[..., :1, :]).reshape(*x.shape[:-2], 10)


def commands(r):
    return np.array(r['u'])[:, 0]*r['stride']


def train(rows, rounding=False, broken=False):
    x = np.stack([design(commands(r)) for r in rows])
    if broken:
        x = np.roll(x, len(x)//2, axis=0)
    x = x.reshape(-1, x.shape[-1])
    y = np.stack([displacement(r['q'], rounding) for r in rows]).transpose(0, 2, 1, 3)
    weights = np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]), x.T@y.reshape(len(x), -1))
    return weights.reshape(len(weights), 2, 10)


def losses(model, u, q, rounding):
    y = displacement(q, rounding)
    pred = np.einsum('i,ijk->jk', design(u), model)
    return np.sum((pred-y)**2, axis=1)


def evaluate(rows, rounding=False, broken=False):
    model = train([r for r in rows if r['game'] < 8], rounding, broken)
    test = [r for r in rows if r['game'] >= 8]
    # CL910 selects the nearest of two centroids. With loss vectors and
    # these anchors, the same evaluator selects the smaller loss exactly
    # in real arithmetic. Rescale to squared milliradians for stability.
    centers = np.array([[[0., 1.]]*2, [[1., 0.]]*2])
    transformed = []
    for r in test:
        costs = []
        for q in r['q']:
            pair = []
            for i, u in enumerate(commands(r)):
                e = losses(model, u, q[i], rounding)*1.e6
                assert trial.identify(centers, i, e) == int(e.argmin())
                pair.append(e.tolist())
            costs.append(pair)
        transformed.append(dict(r, x=costs))
    logs, stats = {}, {}
    for k in trial.ROLES:
        logs[k] = log = [r for reverse in (False, True) for r in trial.play(transformed, centers, reverse, k)]
        stats[k] = dict(full=trial.counts(log), **{
            sub: trial.counts([r for r in log if r[sub]]) for sub in ('opening', 'restored', 'switch')})
    behavior = (all(stats['carry']['full'][f] > stats[k]['full'][f]
                    for f in ('legal', 'stable') for k in ('reset', 'stock', 'reduced'))
                and stats['carry']['restored']['legal'] >= stats['reset']['restored']['legal'])
    return dict(weights=model.tolist(), stats=stats, logs=logs, behavior=behavior)


def run():
    start = process_time()
    files = {Path(__file__), Path(trial.__file__), Path(trial.study.__file__), ROOT/'PROTOCOL.md'}
    old = load(DATA/'results.json', files)
    rows = [r for i in range(4) for r in load(DATA/f'case-{i}.json.gz', files)['rows']]
    rows.sort(key=lambda r: (r['game'], r['leg']))
    assert trial.evaluate(rows)['logs'] == old['logs']
    runs = {}
    for label, rounding in (('native', False), ('count', True)):
        for broken in (True, False):
            name = label+('_broken' if broken else '')
            d = runs[name] = evaluate(rows, rounding, broken)
            for role in ('stock', 'reduced', 'supplied'):
                assert d['stats'][role]['full']['legal'] == old['stats'][role]['full']['legal']
            if not broken:
                baseline = [q['stats']['carry']['full']['identified'] for q in (old, runs[label+'_broken'])]
                d['recognition'] = d['stats']['carry']['full']['identified'] > max(baseline)
            print(name, d['behavior'], d['stats']['carry']['full'], d['stats']['reset']['full'])
    worker._write(ROOT/'results.json', dict(runs=runs, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run()
