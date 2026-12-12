"""Censored credit in historical repair practice. No online physics queries."""
from pathlib import Path
import sys
from math import comb

import numpy as np

from .tt4_transfer_trial import _read, _write, _hash


ROOT = Path('artifacts/tt1010_practice_credit')
PLAN = ROOT / 'protocol.json'
SOURCES = {886: 'intervention_credit', 887: 'credit_transfer', 956: 'motion_planes',
           978: 'practice_order', 966: 'pitch_transfer', 991: 'novel_transfer'}


def source(i):
    return Path(f'artifacts/tt{i}_{SOURCES[i]}')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__).resolve().relative_to(Path.cwd())]
    for i in SOURCES:
        folder = source(i)
        files.extend([folder / 'protocol.json', folder / 'summary.json'])
    _write(PLAN, dict(
        pins={str(f): _hash(f) for f in files},
        design='Historical acquisition only. Condition on a real failure. Spend '
        'at most four different action changes (two if just three available). '
        'Stop on first legal repair. Cost = attempts plus one for unresolved. '
        'Source matrices are already-paid training with all awards. On target '
        'reveal selected bits only. Compare carried versus frozen, empty, '
        'source base wins or faults only, online reward or error only, ignoring '
        'the pattern of failed probes, and exact random without replacement. '
        'TT886 to TT887 and TT956 to TT978 as archived. TT966 and TT991 split '
        'at game 12. Exclude reference disagreements. Independent banks. '
        'Report all four separately since approach sets can overlap. '
        'Source aggregates and previous studies known. No fresh evidence.',
        gate='For meaningful new transfer seek 15 percent cheaper than exact '
        'random on both existing transfer pairs. For continued acquisition '
        'require less cost than frozen, cold and both online ablations on '
        'at least two panels and no extra unresolved cases versus frozen on '
        'any panel. Do not fit thresholds on these results.'))


def records(i):
    folder = source(i)
    plan = _read(folder / 'protocol.json')
    s = _read(folder / 'summary.json')
    assert _hash(folder / 'protocol.json') == s['protocol']
    hashes = s['files']
    prefix = 'game' if i == 966 else 'point'
    if isinstance(hashes, list):
        hashes = {f'{prefix}-{j:02}.json': h for j, h in enumerate(hashes)}
    for j, (name, h) in enumerate(sorted(hashes.items())):
        f = folder / name
        assert _hash(f) == h
        z = _read(f)
        assert z['protocol'] == s['protocol']
        for k, r in enumerate(z['rows']):
            if i in (886, 887):
                x = np.eye(3)[r['role'] - 1] * 2
                base, *y = [a['legal'] for a in r['results']]
                paid, game = base, z['source']['parent']
            elif i in (956, 978):
                x = np.array(r['c']['key'])
                base, paid, game = r['prior'], r['c']['paid'], j
                y = r['previous'] + r['random']
            elif i == 966:
                x = np.eye(4)[r['group']] * 2
                base, *y = r['legal']
                paid, game = r['paid'], j
            else:
                job = plan['jobs'][j]
                game = int(job['f'].split('-')[-1].split('.')[0])
                case = job['cases'][k]
                assert case['paid'] == r['paid']
                x = np.array(case['key'])
                base, paid, y = r['prior'], r['paid'], sum(r['offers'], [])
            if paid == base:
                yield game, x, bool(base), np.asarray(y, int)


def panels():
    for title, a, b in [('margin', 886, 887), ('right', 956, 978)]:
        yield title, list(records(a)), list(records(b))
    for title, i in [('pitch', 966), ('novel', 991)]:
        data = list(records(i))
        yield title, [r for r in data if r[0] < 12], [r for r in data if r[0] >= 12]


class Practice:
    """Store attempted outcomes. -1 means the movement has never been tried here."""

    def __init__(self, source_rows, width, mode):
        self.mode = mode
        self.width = width
        self.rows = [r for r in source_rows if mode != 'cold' and
                     not (mode == 'prior_wins' and not r[2]) and
                     not (mode == 'prior_faults' and r[2])]

    def choose(self, x, failed):
        score = np.zeros(self.width)
        if self.rows:
            _, cues, won, grades = zip(*self.rows, strict=True)
            y = np.stack(grades)
            # Public cue distance downweights dissimilar situations, but
            # preserves a global prior even for never-before-seen commands.
            w = 1 / (1 + np.sum((np.stack(cues) - x)**2, axis=1))
            if failed and self.mode != 'marginal':
                # An earlier success of a probe which just failed is evidence
                # against reusing that example. Unknown probes cast no vote.
                w *= .1**(y[:, failed] == 1).sum(axis=1)
            # Successful original strokes differ from rescue attempts.
            # Collectively count their intervention results as one example.
            wins = np.asarray(won)
            w[wins] /= max(w[wins].sum(), 1.)
            score = (.25 + w @ (y == 1)) / (1 + w @ (y >= 0))
        score[failed] = -1
        return int(np.argmax(score))

    def trial(self, x, award, budget):
        failed = []
        labels = np.full(self.width, -1, int)
        for _ in range(budget):
            j = self.choose(x, failed)
            paid = bool(award(j))
            if self.mode not in ('frozen', 'errors' if paid else 'rewards'):
                labels[j] = int(paid)
            if paid:
                break
            failed.append(j)
        if (labels >= 0).any():
            self.rows.append((None, x, False, labels))
        return dict(actions=failed + ([j] if paid else []), solved=paid, cost=len(failed)+1)


def random_score(trials, budget):
    n = len(trials[0][-1])
    curve = np.array([[comb(n-int(y.sum()), j) / comb(n, j) for j in range(budget+1)]
                      for _, _, _, y in trials])
    return dict(first=float(sum(1-curve[:, 1])), solved=float(sum(1-curve[:, -1])),
                cost=float(curve.sum()))


def compare(train, target):
    trials = [r for r in target if not r[2]]
    width = len(trials[0][-1])
    budget = min(4, width-1)
    scores = dict(random=random_score(trials, budget))
    paths = {}
    for mode in ('carry', 'cold', 'frozen', 'prior_wins', 'prior_faults',
                 'errors', 'rewards', 'marginal'):
        practice = Practice(train, width, mode)
        traces = [practice.trial(x, y.__getitem__, budget) for _, x, _, y in trials]
        paths[mode] = traces
        scores[mode] = dict(first=sum(z['cost'] == 1 for z in traces),
                            solved=sum(z['solved'] for z in traces),
                            cost=sum(z['cost'] for z in traces))
    return dict(n_source=len(train), source_trials=len(train)*width, n_target=len(target),
                misses=len(trials), possible=sum(bool(y.any()) for _, _, _, y in trials),
                scores=scores, budget=budget, paths=paths)


def run():
    assert all(_hash(Path(f)) == h for f, h in _read(PLAN)['pins'].items())
    results = {title: compare(train, target) for title, train, target in panels()}
    for title, r in results.items():
        print(title, r['misses'], r['possible'], r['scores'])
    s = {k: v['scores'] for k, v in results.items()}
    transfer = all(s[k]['carry']['cost'] <= .85*s[k]['random']['cost']
                   for k in ('margin', 'right'))
    online = sum(all(p['carry']['cost'] < p[k]['cost']
                     for k in ('frozen', 'cold', 'errors', 'rewards'))
                 for p in s.values()) >= 2 and all(
                     p['carry']['solved'] >= p['frozen']['solved'] for p in s.values())
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), results=results,
                                       transfer=transfer, online=online))


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()
