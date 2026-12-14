"""CL011. Exactly one award revealed per archived arrival between task switches."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from .early_recovery import digest

ROOT = Path('artifacts/cl011_one_pass')
RAPID = ROOT.parent/'tt2310_rapid_practice'
DEEP = ROOT.parent/'tt2313_drill_reuse'
ROLES = ('carry', 'frozen', 'cold', 'reset', 'wins', 'faults', 'uniform', 'primary')


@dataclass
class Samples:
    x: np.ndarray
    y: np.ndarray
    stable: np.ndarray
    launch: np.ndarray


def load():
    pins = {}
    def pin(f):
        pins[str(f)] = digest(f)
        return f

    def read(f):
        return json.loads(pin(f).read_text())

    def bank(folder, name):
        f = pin(folder/f'{name}.npz')
        assert read(f.with_suffix('.json')) == dict(data=digest(f), plan=digest(pin(folder/'protocol.json')))
        with np.load(f) as data:
            return dict(data)

    options = read(ROOT.parent/'tt2312_reuse_budget/summary.json')['order']['coverage']
    assert options == [0, 37, 29, 8, 30, 41]
    banks = [bank(RAPID, name) for name in ('carry', 'start', 'zero')]
    for b in banks[1:]:
        np.testing.assert_array_equal(b['prefix'], banks[0]['prefix'])
        np.testing.assert_array_equal(b['keys'], banks[0]['keys'])
    y, shifts = [np.concatenate([b[k] for b in banks], 1)[:, options] for k in ('legal','shifts')]
    cases = {r['prefix']: r for r in read(ROOT.parent/'cl007_early_recovery/cases.json')['cases']}
    rows = [cases[p] for p in banks[0]['prefix']]
    assert [r['panel'] for r in rows] == ['tt2260']*14+['tt2280']*10+['tt2290']*10
    blocks = {}
    for key, ix in zip(('practice','A','B'), (slice(14), slice(14,24), slice(24,34))):
        blocks[key] = Samples(banks[0]['keys'][ix], y[ix].astype(bool), shifts[ix].all(-1),
                              np.array([r['launch'] for r in rows[ix]]))
    parts = [bank(DEEP, f'part-{j}') for j in range(3)]
    order = np.argsort(np.concatenate([p['i'] for p in parts]))
    d = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(d['i'], np.arange(43))
    assert read(DEEP/'protocol.json')['modes'][0] == 'coverage'
    cuts = {r['prefix']: r for j in range(4)
            for r in read(ROOT.parent/f'tt2103_drill_cuts/{j}/summary.json')['rows']}
    matches = [cuts[p] for p in d['prefix']]
    np.testing.assert_allclose(d['key'][:, 4]*.65, [r['onset'][4] for r in matches])
    blocks['D'] = Samples(d['key'], d['out'][:, 0, :6, 0].astype(bool),
                          d['shifts'][:, 0, :6].all(-1), np.array([r['launch'] for r in matches]))
    families = [set(b.launch) for b in blocks.values()]
    assert sum(map(len, families)) == len(set.union(*families))
    assert all(not np.any(b.stable & ~b.y) and b.x.shape == (len(b.y), 11) for b in blocks.values())
    known = np.ones((14, 6), bool)
    for j, option in enumerate(options):
        if option % 15:
            known[option % 15 - 1, j] = False
    return blocks, known, pins


class Memory:
    def __init__(self, prior, known, role):
        self.role = role
        self.scale = np.maximum(prior.x.std(0), 1e-6)
        self.samples = [] if role in ('cold', 'primary') else [
            (prior.x[i], j, prior.y[i, j]) for i, j in zip(*np.where(known))]

    def choose(self, x):
        if not self.samples:
            return 0
        xs, action, won = map(np.array, zip(*self.samples))
        weight = np.ones(len(xs)) if self.role == 'uniform' else np.exp(
            -.5 * np.mean(((xs-x)/self.scale)**2, axis=1))
        hits = np.bincount(action, weight*won, minlength=6)
        total = np.bincount(action, weight, minlength=6)
        return int(np.argmax((1+hits)/(4+total)))

    def observe(self, x, j, won):
        if self.role in ('frozen','primary') or (self.role == 'wins' and not won) or (
                self.role == 'faults' and won):
            return
        self.samples.append((x, j, won))


def score(b, actions):
    index = np.arange(len(actions)), np.array(actions)
    return b.y[index], b.stable[index]


def replay(blocks, known, order, role):
    def initial():
        return Memory(blocks['practice'], known, role)
    memory = initial()
    first = blocks[order[0]]
    history = []
    for name in order:
        if role == 'reset':
            memory = initial()
        b = blocks[name]
        for i, x in enumerate(b.x):
            j = memory.choose(x)
            won = bool(b.y[i, j])
            history.append(j)
            memory.observe(x, j, won)
        if name in (order[0], 'D'):
            probe = score(first, [memory.choose(x) for x in first.x])[0]
            if name == 'D':
                retention = contrast(probe, before)
            else:
                before = probe
    return history, retention


def contrast(y, base):
    return dict(before=int(base.sum()), after=int(y.sum()), gained=int((y & ~base).sum()),
                displaced=int((~y & base).sum()), net=int(y.sum()-base.sum()))


def evaluate(blocks, known, order):
    joined = Samples(*(np.concatenate([getattr(blocks[k], field) for k in order])
                       for field in Samples.__annotations__))
    fast = joined.x[:, 4]*.65 <= -4.
    choices = {role: replay(blocks, known, order, role) for role in ROLES}
    results = {}
    for role, (actions, retention) in choices.items():
        won, paired = score(joined, actions)
        controls = {}
        for ref in ('cold', 'frozen'):
            controls[ref] = contrast(won, score(joined, choices[ref][0])[0])
            controls[ref]['changed'] = int(np.sum(np.array(actions) != choices[ref][0]))
        by_block = {}
        for name, ix in zip(order, (slice(10), slice(10,53), slice(53,63))):
            by_block[name] = dict(first=int(won[ix][0]), first_five=int(won[ix][:5].sum()),
                                  wins=int(won[ix].sum()), paired=int(paired[ix].sum()))
        results[role] = dict(wins=int(won.sum()), paired=int(paired.sum()), fast=int(won[fast].sum()),
                             by_block=by_block, controls=controls, retention=retention, actions=actions,
                             earned=won.astype(int).tolist(), survived=paired.astype(int).tolist())
    c = results['carry']
    passed = (all(c['controls'][k]['net'] >= 2 for k in ('cold','frozen'))
              and all(c['wins'] > results[k]['wins'] for k in ('wins','faults'))
              and c['paired'] >= results['frozen']['paired'] and c['retention']['net'] >= 0)
    return dict(advance=passed, results=results)


def report():
    blocks, known, pins = load()
    coverage = {}
    for k, b in blocks.items():
        if k == 'practice':
            continue
        fast = b.x[:, 4]*.65 <= -4.
        coverage[k] = dict(n=len(b.y), launches=b.launch.tolist(), fast=int(fast.sum()),
                           fast_any=int(b.y[fast].any(1).sum()), any=int(b.y.any(1).sum()),
                           stable=int(b.stable.any(1).sum()), options=b.y.sum(0).tolist())
    studies = {k: evaluate(blocks, known, k) for k in ('ADB','BDA')}
    for p in [ROOT/'PROTOCOL.md', Path(__file__).resolve().relative_to(Path.cwd())]:
        pins[str(p)] = digest(p)
    return dict(advance=all(v['advance'] for v in studies.values()), studies=studies,
                coverage=coverage, pins=pins)


if __name__ == '__main__':
    results = report()
    (ROOT/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    print(results['coverage'])
    for key, study in results['studies'].items():
        print(key, study['advance'])
        for name, r in study['results'].items():
            print(name, r['wins'], r['paired'], r['fast'], r['controls']['frozen']['changed'],
                  r['retention']['net'], [r['by_block'][k]['wins'] for k in key])
