"""CL1679. Grouped transfer of CL1678 choices on saved action outcomes only."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import opening_tree as tree

ROOT = Path('artifacts/cl1679_arrival_transfer')
LOCK = '9b57f06af746b80e4b96933230b1d918d6fd3eafe8f8d6f42642abac78138d89'
PANELS = ('switch', 'gentle')
LEARNERS = ('tree', 'without_history', 'erased', 'pooled', 'protected', 'stump', 'two')
AUDITS = ('all_data', 'best_late', 'best_two', 'best', 'original')


def load(files):
    """Check the release-to-cue association and record the inactive offers."""
    path = tree.ROOT/'fit.json'
    known = json.loads(path.read_bytes())
    assert tree.src.pins(list(map(Path, known['pins']))) == known['pins']
    files.extend([path, Path(tree.__file__), *map(Path, known['pins'])])
    raw = json.loads(gzip.decompress(tree.EXPERIENCE.read_bytes()))
    assert tree.src.pins(list(map(Path, raw['pins']))) == raw['pins']
    x, late, n = tree.samples(files)
    meta, waits = [], []
    for read in (tree.old.switch, tree.film.histories):
        for history in read(files):
            past = []
            for e in history:
                item = dict(panel=e['panel'], **{k: e['r'][k] for k in ('group', 'offer', 'seed')})
                if not e['frames']:
                    waits.append(item)
                    continue
                idx = len(meta)
                saved = raw['rows'][idx]
                assert all(saved[k] == v for k, v in item.items())
                np.testing.assert_array_equal(n[idx], saved['grid'])
                f = e['frames'][0]
                o = f['opening']
                now = tree.features(e['origin'], f['choice']['originalH'], o['rise']/o['ratio'], past)
                np.testing.assert_array_equal(now, x[idx])
                assert e['cut'] < e['stop'] and late[idx] == (e['ratio'] > tree.RATIO)
                meta.append(dict(item, level=saved['level'], original=saved['choices']))
                slope = tree.drift.slope(e)
                if slope is not None:
                    past.append(slope)
    assert len(meta) == 45 and len(waits) == 3
    assert tree.fit(x, late, tree.utility(n)) == known['tree']
    return meta, waits, x, late, n, known['tree']


def fold_ids(meta, split):
    if split not in ('setup', 'panel'):
        raise ValueError('Hold out a setup or panel')
    labels = np.array([r['panel'] + (str(r['group']) if split == 'setup' else '') for r in meta])
    for label in np.unique(labels):
        yield str(label), np.flatnonzero(labels != label), np.flatnonzero(labels == label)


def protective_rank(n, late):
    """Choose both continuations on training examples, independent of the test set."""
    floor = n.min((1, 2))
    utility = tree.utility(n)
    plans = []
    for a in range(n.shape[3]):
        totals = np.zeros(3)
        pair = []
        for band in (False, True):
            idx = late == band
            f = floor[idx, a]
            v = utility[idx, a]
            z = np.stack([(f > 0).sum(0), f.sum(0), v.sum(0)])
            j = max(range(z.shape[1]), key=lambda k: tuple(z[:, k]))
            totals += z[:, j]
            pair.append(j)
        plans.append(dict(a=a, b=pair, rank=totals.tolist()))
    return sorted(plans, key=lambda p: tuple(p['rank']), reverse=True)


def stump(x, late, z, full):
    """CL1678 uses the parent's best two leaf values when choosing its split."""
    if 'children' not in full:
        return full
    right = x[:, full['column']] > full['cut']
    children = [tree.fit(x[i], late[i], z[i], cols=()) for i in (~right, right)]
    return dict(full, children=children)


def train(x, late, n):
    z = tree.utility(n)
    full = tree.fit(x, late, z)
    rank = protective_rank(n, late)
    candidates = [p['a'] for p in rank[:2]]
    limited = np.full_like(z, -1.e4)
    limited[:, candidates] = z[:, candidates]
    return dict(tree=full, without_history=tree.fit(x, late, z, range(3)), erased=full,
                pooled=tree.fit(x, late, z, cols=()), protected=rank[0],
                stump=stump(x, late, z, full), two=tree.fit(x, late, limited),
                candidates=candidates)


def choose(model, x, revised):
    leaf = tree.decide(model, x)
    return leaf['a'], leaf['b'][int(revised)]


def predict(models, x, late):
    """The public readout has no grid, launch key or outcome argument."""
    result = {}
    for key in LEARNERS:
        cues = x.copy()
        if key == 'erased':
            cues[:, 3:] = 0.
        result[key] = np.array([choose(models[key], t, b) for t, b in zip(cues, late, strict=True)])
    assert np.isin(result['two'][:, 0], models['candidates']).all()
    return result


def hindsight(n, openings=None):
    """Evaluator only. Both arms and every shift receive the same decision."""
    m = len(n)
    if openings is None:
        openings = np.broadcast_to(np.arange(n.shape[3]), (m, n.shape[3]))
    floor = n.min((1, 2))
    total = n.sum((1, 2))
    rank = floor*(1+total.max())+total
    available = rank[np.arange(m)[:, None], openings]
    i, b = np.unravel_index(available.reshape(m, -1).argmax(1), available.shape[1:])
    return np.stack([openings[np.arange(m), i], b], axis=1)


def receipt(grid, pair):
    # The archived CL1667 original used separate measured response histories.
    choices = np.broadcast_to(pair, (2, 2))
    a, b = choices.T
    values = grid[np.arange(2), :, a, b]
    return dict(choice=pair, timed=values, floor=values.min())


def evaluate(meta, x, late, n, known, split):
    rows, models = [], {}
    for label, fit, test in fold_ids(meta, split):
        trained = train(x[fit], late[fit], n[fit])
        cases = predict(trained, x[test], late[test])
        # The following choices must never influence the fitted policies.
        trial = n[test]
        cases.update(all_data=np.array([choose(known, x[i], late[i]) for i in test]),
            best_late=hindsight(trial, cases['tree'][:, :1]),
            best_two=hindsight(trial, np.tile(trained['candidates'], (len(test), 1))),
            best=hindsight(trial), original=np.array([meta[i]['original'] for i in test]))
        models[label] = dict(train=[meta[i]['seed'] for i in fit],
                             test=[meta[i]['seed'] for i in test], policies=trained)
        for j, i in enumerate(test):
            table = {name: receipt(n[i], pairs[j]) for name, pairs in cases.items()}
            rows.append(dict(meta[i], fold=label, x=x[i], revised=late[i], table=table))
    return models, sorted(rows, key=lambda r: r['seed'])


def summarize(rows):
    setup = np.array([r['panel']+str(r['group']) for r in rows])
    offer = np.array([r['offer'] for r in rows])
    weak = np.array([r['level'] == .62 for r in rows])
    base = np.array([r['table']['tree']['floor'] for r in rows])
    out = {}
    for role in LEARNERS + AUDITS:
        data = [r['table'][role] for r in rows]
        q = np.array([d['timed'] for d in data])
        y = q.min((1, 2))
        d = base-y
        zero = np.flatnonzero((base == 0) & (y > 0))
        out[role] = dict(hits=y.sum(), first=(y >= 1).sum(), pairs=(y >= 2).sum(),
            triples=(y >= 3).sum(), first_offer=y[offer == 0].sum(),
            first_offer_scored=(y[offer == 0] >= 1).sum(),
            by_offer=[y[offer == i].sum() for i in range(6)],
            weak=[(y[weak] > 0).sum(), y[weak].sum()], lively=[(y[~weak] > 0).sum(), y[~weak].sum()],
            nominal=q[:, :, 1].sum(0), nominal_first=(q[:, :, 1] >= 1).sum(0),
            lost_first=[rows[i]['seed'] for i in zero],
            saved_first=[r['seed'] for r, x, z in zip(rows, base, y, strict=True) if x and not z],
            gain=d.clip(min=0).sum(), loss=(-d).clip(min=0).sum(),
            omit={s: d[setup != s].sum() for s in np.unique(setup)},
            changed=sum(np.any(t['choice'] != r['table']['tree']['choice'])
                        for r, t in zip(rows, data, strict=True)) if role != 'original' else None,
            openings=sorted({int(t['choice'][0]) for t in data}) if role != 'original' else None)
    return out


def encode(o):
    if isinstance(o, (np.generic, np.ndarray)):
        return o.tolist()
    raise TypeError(type(o))


def main():
    plan = ROOT/'PROTOCOL.md'
    assert sha256(plan.read_bytes()).hexdigest() == LOCK
    files = [plan, Path(__file__)]
    meta, waits, x, late, n, known = load(files)
    result = dict(inactive=waits, features=tree.FEATURES, ticks=[-6, 0, 6])
    for split in ('setup', 'panel'):
        folds, rows = evaluate(meta, x, late, n, known, split)
        stats = dict(all=summarize(rows))
        for name in PANELS:
            stats[name] = summarize([r for r in rows if r['panel'] == name])
        result[split] = dict(folds=folds, rows=rows, stats=stats)
        print(split, [(k, int(v['hits']), int(v['first']), int(v['pairs']))
                      for k, v in stats['all'].items()], flush=True)
    result.update(cpu=tree.ref.job.cpu(), pins=tree.src.pins(files))
    with (ROOT/'results.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(result, default=encode, separators=(',', ':'),
                                           allow_nan=False).encode(), mtime=0))
    print('CPU', result['cpu'])


if __name__ == '__main__':
    main()
