"""Fit a direction from complementary intervention pairs on previous shots."""
from pathlib import Path
from dataclasses import dataclass
import sys

import numpy as np

from . import tt1010_practice_credit as T
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1011_opposite_credit')
PLAN = ROOT / 'protocol.json'
MODES = ('carry', 'cold', 'frozen', 'wins', 'faults', 'pooled', 'full')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__).resolve().relative_to(Path.cwd()), T.PLAN]
    for i in (959, 956, 966, 978):
        path, = Path('artifacts').glob(f'tt{i}_*')
        files.extend([path / 'protocol.json', path / 'summary.json'])
    _write(PLAN, dict(
        pins={str(f): _hash(f) for f in files},
        method='Use opposed edits. Before seeing the baseline or any probe '
        'award, choose a direction from the signed contrasts of previous '
        'pairs, and abstain on nonpositive net past evidence. For training '
        'always grade the original and both signs of the chosen axis. '
        'Record cost to first success (three if neither succeeds) on original '
        'misses, first wins and direct gains and losses including wins. '
        'These are rehearsal outcomes. Charge the full two probes for '
        'learning even when the first wins. Full prior training outcomes '
        'available, separate memories per panel. Wins and faults ablate by '
        'original outcome throughout, full gives all probes after each trial. '
        'Compare with exact random oriented axis. Historical TT956 to TT978, '
        'TT959 first random population and TT966 pitch signs split at game '
        '12, then TT992 to TT969 if the same actions are collected. Retain '
        'all matching original grades. Never use proposal results for choice.',
        decision='For faster practice require >=15 percent cost reduction vs '
        'random, lower than cold, >=2 more first successes than random, '
        'and for new learning also beat frozen and both outcome ablations. '
        'For a live proposal seek >=3 net with <=1 spoiled win. Score by '
        'panel, no parameter tuning.'))


@dataclass(frozen=True)
class Row:
    game: int
    launch: str
    x: np.ndarray
    base: bool
    y: np.ndarray


def pack(job, x, base, y):
    g = _read(Path(job['f']))
    pt = g['point'] if 'point' in g else g['points'][job['j']]
    return Row(job['i'], pt['card']['id'], np.asarray(x), bool(base), np.asarray(y, int))


def historical():
    p = _read(T.source(956) / 'protocol.json')
    assert p['axes'] == _read(T.source(978) / 'protocol.json')['axes']
    theta = np.arange(4) * np.pi / 4
    ring = np.stack([np.cos(theta), np.sin(theta)], 1)
    actions = np.concatenate([np.stack([ring @ np.array(v), -ring @ np.array(v)], 1)
                              .reshape(8, -1) for v in p['axes'].values()])
    def right(i):
        jobs = _read(T.source(i) / 'protocol.json')['jobs']
        return [pack(jobs[j]['job'], x, base, y) for j, x, base, y in T.records(i)]
    yield 'right', actions, right(956), right(978)
    path = Path('artifacts/tt959_low_feedback')
    p = _read(path / 'protocol.json')
    f = path / 'fit.json.gz'
    assert _hash(f) == _read(path / 'summary.json')['fit']
    fit = _read(f)['history'][0]
    jobs = [(b['job'], c) for b in p['jobs']['practice'] for c in b['cases']]
    low = []
    for (job, c), (base, *y) in zip(jobs, fit['paid'], strict=True):
        assert c['paid'] == base
        i = int(job['f'].split('-')[-1].split('.')[0])
        x = np.array(c['view']) / [2., .12, .04, 1., 1., 1.5]
        low.append(pack(dict(job, i=i), x, base, y))
    pitch = []
    path = T.source(966)
    p = _read(path / 'protocol.json')
    for j, h in enumerate(_read(path / 'summary.json')['files']):
        f = path / f'game-{j:02}.json'
        assert _hash(f) == h
        for r in _read(f)['rows']:
            base, a, _, b = r['legal']
            assert r['paid'] == base
            pitch.append(pack(dict(p['jobs'][j], j=r['j']), 2*np.eye(4)[r['group']], base, [a,b]))
    for name, data, acts in [('low', low, np.array(fit['params'])[1:].reshape(24, -1)),
                             ('pitch', pitch, np.array([[1.], [-1.]]))]:
        yield name, acts, [r for r in data if r.game < 12], [r for r in data if r.game >= 12]


def shifts(path):
    p = _read(path / 'protocol.json')
    s = _read(path / 'summary.json')
    assert s['protocol'] == _hash(path / 'protocol.json')
    rows = []
    for j, (b, h) in enumerate(zip(p['jobs'], s['files'], strict=True)):
        f = path / f'point-{j:02}.json'
        assert _hash(f) == h
        i = int(b['f'].split('-')[-1].split('.')[0])
        for r, c in zip(_read(f)['rows'], b['cases'], strict=True):
            assert r['c'] == c
            base, *y = r['paid']
            if c['paid'] == base:
                rows.append(pack(dict(b, i=i), c['key'], base, y))
    return np.asarray(p['acts'])[1:] / [.05, .05, 1.2], rows


class Learner:
    def __init__(self, actions, mode):
        self.mode = mode
        self.unit = actions / np.linalg.norm(actions, axis=1, keepdims=True)
        similarity = self.unit @ self.unit.T
        self.opposite = similarity.argmin(1)
        np.testing.assert_allclose(self.unit[self.opposite], -self.unit, atol=1.e-8)
        self.axes = np.flatnonzero(np.arange(len(actions)) < self.opposite)
        assert len(self.axes)*2 == len(actions)
        self.similarity = similarity
        self.history = []

    def learn(self, x, base, pairs):
        if self.mode == ('faults' if base else 'wins'):
            return
        # Both signs are tried. A retained original win or an unsolved fault
        # contributes no advantage. A lost win contributes negative credit.
        direction = np.zeros(len(self.unit))
        net = np.zeros(len(self.unit))
        for a, u, v in pairs:
            s = self.similarity[a]
            direction += (int(u) - int(v)) * s
            net += (int(u)-int(base))*np.maximum(s, 0)**2
            net += (int(v)-int(base))*np.minimum(s, 0)**2
        self.history.append((x, direction / len(pairs), net / len(pairs)))

    def choose(self, x):
        if not self.history:
            return 0, False
        keys, directions, nets = zip(*self.history, strict=True)
        d = np.sum((np.asarray(keys)-x)**2, axis=1)
        w = np.ones_like(d) if self.mode == 'pooled' else 1/(1+d)
        orientation = w @ np.stack(directions)
        a = int(np.argmax(orientation))
        return a, bool((w @ np.stack(nets))[a] > 0 and orientation[a] > 0)


def stream(acts, source, target, mode):
    learner = Learner(acts, mode)
    def observe(r, axes):
        learner.learn(r.x, r.base, [(a, r.y[a], r.y[learner.opposite[a]]) for a in axes])
    if mode != 'cold':
        for r in source:
            observe(r, learner.axes)
    trials = []
    for r in target:
        a, use = learner.choose(r.x)
        b = learner.opposite[a]
        trials.append(dict(game=r.game, a=a, use=use, base=int(r.base),
                           first=int(r.y[a]), second=int(r.y[b])))
        if mode != 'frozen':
            observe(r, learner.axes if mode == 'full' else [a])
    return trials


def metrics(trials):
    m = [r for r in trials if not r['base']]
    return dict(first=sum(r['first'] for r in m),
                solved=sum(max(r['first'], r['second']) for r in m),
                cost=sum(3-2*r['first']-(1-r['first'])*r['second'] for r in m),
                saved=sum(r['use']*r['first'] for r in m),
                lost=sum(r['base']*r['use']*(1-r['first']) for r in trials))


def score(acts, source, target):
    assert not {r.launch for r in source}.intersection(r.launch for r in target)
    assert all(len(r.y) == len(acts) for r in source+target)
    opp = Learner(acts, 'carry').opposite
    cases = np.stack([r.y for r in target if not r.base])
    first = float(cases.mean(1).sum())
    solved = float(np.maximum(cases, cases[:, opp]).mean(1).sum())
    random = dict(first=first, solved=solved, cost=3*len(cases)-first-solved)
    paths = {mode: stream(acts, source, target, mode) for mode in MODES}
    stats = {k: metrics(v) for k,v in paths.items()}
    a = stats['carry']
    faster = (a['cost'] <= .85*random['cost'] and a['cost'] < stats['cold']['cost']
              and a['first'] >= first+2)
    return dict(source=len(source), target=len(target), misses=len(cases),
                source_probes=len(acts)*len(source), target_probes=2*len(target),
                possible=int(cases.any(1).sum()), random=random, stats=stats, paths=paths,
                faster=faster, online=faster and all(a['cost'] < stats[k]['cost']
                for k in ('frozen', 'wins', 'faults')), live=a['saved']-a['lost'] >= 3 and a['lost'] <= 1)


def run(destination=None):
    assert all(_hash(Path(f)) == h for f, h in _read(PLAN)['pins'].items())
    if destination:
        src = Path('artifacts/tt992_target_space')
        acts, train = shifts(src)
        other, test = shifts(Path(destination))
        np.testing.assert_array_equal(acts, other)
        result = dict(shift=score(acts, train, test))
        output = ROOT / 'target.json'
        pins = {str(p): _hash(p) for folder in (src, Path(destination))
                for p in (folder/'protocol.json', folder/'summary.json')}
    else:
        result = {name: score(acts, train, test) for name, acts, train, test in historical()}
        output, pins = ROOT / 'summary.json', {}
    for k,r in result.items():
        print(k, r['misses'], r['possible'], r['random'], r['stats'])
    _write(output, dict(protocol=_hash(PLAN), pins=pins, result=result))


if __name__ == '__main__':
    {'run': run, 'design': design}[sys.argv[1]](*sys.argv[2:])
