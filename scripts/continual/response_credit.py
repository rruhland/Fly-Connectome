"""CL942. Map observed response to timing preference from paired practice and online reward."""
from pathlib import Path
from time import process_time

import numpy as np

from . import drive_observer as motion, drive_observer_score as practice
from .flight_lessons_score import load, digest
from .drive_practice import native, job, _write

ROOT = Path('artifacts/cl942_response_credit')
TRANSFER = Path('artifacts/cl236_drive_transfer')
ROLES = ('carry', 'fixed', 'reset', 'cold', 'scrambled', 'rule', 'lead0', 'lead1', 'lead2', 'lead3')


def read(folder, files):
    chunks = [native.checked(folder/f'trial-{i}.npz', files) for i in range(4)]
    limits = chunks[0]['limits']
    assert all(np.array_equal(z['limits'], limits) for z in chunks)
    merged = {k: np.concatenate([z[k] for z in chunks]) for k in chunks[0] if k != 'limits'}
    order = np.argsort(merged['index'])
    return {k: v[order] for k, v in merged.items()}, limits


def response(models, q, ref, commands, limits):
    # Each prefix ends with the encoder after the sixth common command.
    assert q.shape[1:] == (7, 5) and commands.shape[1:] == (6, 5)
    q = motion.encoder(q)
    r = [ref]
    stride, low, high = limits[:, :5]
    for delta in commands.transpose(1, 0, 2):
        r.append(np.clip(r[-1]+delta*stride, low, high))
    r = np.stack(r, axis=1)

    def span(x, k):
        return x[:, k:k+5].reshape(-1, 5)

    candidates = []
    for refs in (r, r[:, [0, 0, 0, 1, 2, 3, 4]]):
        errors = [m.step(span(q, 0), span(q, 1), span(refs, 0), span(refs, 1), span(refs, 2))
                  - span(q, 2) for m in models]
        a, b = (e.reshape(len(q), -1) for e in errors)
        gap = a-b
        # Project the measured step onto the line segment of predictions.
        alpha = np.clip((a*gap).sum(1)/((gap*gap).sum(1)+motion.UNIT**2), 0., 1.)
        residual = ((a-alpha[:, None]*gap)**2).sum(1)
        candidates.append((residual, alpha))
    lag = np.argmin([v[0] for v in candidates], axis=0)
    fraction = np.choose(lag, [v[1] for v in candidates])
    return np.column_stack(((1-fraction)*(1-lag), fraction*(1-lag),
                            (1-fraction)*lag, fraction*lag))


class Values:
    """Independent timing payoffs with fractional responsibility by observed response."""
    def __init__(self, x, pay):
        self.count = np.ones((4, 4))
        self.total = .5*self.count
        if len(x):
            self.count += x.sum(0)[:, None]
            self.total += x.T@pay

    def predict(self, x):
        return x@(self.total/self.count)

    def update(self, x, action, won):
        self.count[:, action] += x
        self.total[:, action] += x*won


def play(training, pay, test, launches, rule, role, receipt):
    if role == 'cold':
        training, pay = training[:0], pay[:0]
    if role == 'scrambled':
        pay = np.random.default_rng(942).permutation(pay)
    log = []
    for i, x in enumerate(test):
        if not i or (role == 'reset' and launches[i] != launches[i-1]):
            model = Values(training, pay)
        score = model.predict(x)
        if role == 'rule':
            pick = int(rule[i])
        elif role.startswith('lead'):
            pick = int(role[-1])
        else:
            pick = int(np.argmax(score))
        log.append(dict(pick=pick, score=score.tolist()))
        if role in ('carry', 'reset', 'cold', 'scrambled'):
            model.update(x, pick, float(receipt(i, pick)))
    return log


def evaluate(training, pay, x, launches, rule, y):
    # Never share updates between counterfactual bodies for the same launches.
    records = []
    for j in range(x.shape[1]):
        def receipt(i, k):
            return y[i, j, k, 0]
        records.append({k: play(training, pay, x[:, j], launches, rule[:, j], k, receipt)
                        for k in ROLES})
    picks = {k: np.array([[r['pick'] for r in body[k]] for body in records]).T for k in ROLES}
    result = {}
    for name, cols in [('replication', [0, 1, 2, 3]), ('unseen', [0, 4, 2, 5])]:
        def outcomes(k):
            return y[np.arange(len(x))[:, None], np.array(cols)[None], picks[k][:, cols]]
        base = outcomes('lead0')[:, :, 0]
        stats = {}
        for k in ROLES:
            z = outcomes(k)
            won = z[:, :, 0]
            stable = z.all(2)
            change = outcomes('carry')[:, :, 0].astype(int)-won
            best = max([0]+[int(change[launches == u].sum()) for u in np.unique(launches)])
            stats[k] = dict(legal=int(won.sum()), stable=int(stable.sum()), by_body=won.sum(0).tolist(),
                robust=stable.sum(0).tolist(), saved=(won & ~base).sum(0).tolist(),
                lost=(~won & base).sum(0).tolist(), without_best=int(change.sum())-best,
                different=int((picks[k][:, cols] != picks['carry'][:, cols]).sum()))
        a = stats['carry']
        def beats(k, gain):
            return a['legal'] >= stats[k]['legal']+gain and a['stable'] >= stats[k]['stable']
        strongest = max(ROLES[-4:], key=lambda k: (stats[k]['legal'], stats[k]['stable']))
        result[name] = dict(stats=stats, transfer=beats(strongest, 1) and beats('rule', 1),
            update=all(beats(k, 2) for k in ('fixed', 'reset', 'cold')) and stats['fixed']['without_best'] > 0)
    return dict(panels=result, records=records)


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__)}
    files.update(Path(m.__file__) for m in (motion, motion.dynamics, practice, job, native))
    data, _ = practice.load(files)
    models = motion.practice(data['q'], data['ref'])
    train, lim = read(job.ROOT, files)
    test, limits = read(TRANSFER, files)
    np.testing.assert_array_equal(lim, limits)
    a = load(job.ROOT/'results.json', files)
    b = load(TRANSFER/'results.json', files)
    launches = np.array(b['launch'])
    assert not set(launches) & (set(a['launch']) | set(data['launch']))
    np.testing.assert_array_equal(train['index'], np.arange(62))
    np.testing.assert_array_equal(test['index'], np.arange(103, 155))
    ids = [0, 4, 5, 6]
    q = train['q'][:, :, ids, :7]
    np.testing.assert_array_equal(q, np.repeat(q[:, :, :1], 4, axis=2))
    np.testing.assert_array_equal(train['u'][:, ids, :6], np.repeat(train['u'][:, :1, :6], 4, axis=1))
    features = response(models, q[:, :, 0].reshape(-1, 7, 5), np.repeat(train['ref'], 4, axis=0),
                        np.repeat(train['u'][:, 0, :6], 4, axis=0), limits)
    pay = train['outcome'][:, :, ids, 0].reshape(-1, 4)
    np.testing.assert_array_equal(test['q'], np.repeat(test['q'][:, :, :1], 4, axis=2))
    np.testing.assert_array_equal(test['u'][:, :, :, :6], np.repeat(test['u'][:, :, :1, :6], 4, axis=2))
    prefix = test['q'][:, :, 0].reshape(-1, 7, 5)
    ref = test['initial'][:, :, 5:].reshape(-1, 5)
    commands = test['u'][:, :, 0, :6].reshape(-1, 6, 5)
    x = response(models, prefix, ref, commands, limits).reshape(-1, 6, 4)
    rule = np.argmax(np.array(ids) == motion.choose(motion.errors(models, prefix, ref, commands, limits))[:, None],
                     axis=1).reshape(-1, 6)
    result = evaluate(features, pay, x, launches, rule, test['outcome'])
    for name, panel in result['panels'].items():
        print(name, panel['transfer'], panel['update'])
        for k, s in panel['stats'].items():
            print(k, s['legal'], s['stable'], s['by_body'], s['without_best'])
        assert panel['stats']['rule']['legal'] == b[name]['totals']['full']
    _write(ROOT/'results.json', dict(**result, train=features.tolist(),
        pay=pay.tolist(), test=x.tolist(), rule=rule.tolist(), launch=launches.tolist(),
        cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
