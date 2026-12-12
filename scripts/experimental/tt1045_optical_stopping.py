"""When to stop refreshing a known stroke, using paired practice awards."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt995_coached_field as field, tt766_continuous_drive as phase
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1045_optical_stopping')
PLAN = ROOT / 'protocol.json'
LEVELS = (9.5, 8.5, 7.5, 6.5, 5.5, 4.5, 3.5)
RIDGE = 5.


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(field.PLAN)
    files = [Path(__file__), field.PLAN, field.ROOT/'summary.json', Path(field.__file__),
             Path(phase.__file__), Path(phase.Q.__file__), Path(field.U.R.G.__file__),
             Path(field.Fast.__file__), field.Fast.F.PLAN, field.Fast.F.ROOT/'summary.json',
             *map(Path, p['lessons']), *(Path(b['f']) for b in p['jobs'])]
    pins = {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}
    _write(PLAN, dict(pins=pins, levels=LEVELS, ridge=RIDGE,
        method='Keep the TT995 augmented stroke bank, free tracking and encoder feedback. '
        'Vary only when incoming vision stops updating the strike. Compare TT767 to '
        'the first incoming estimate at each remaining-time threshold from +6 to +20. '
        'Model stop-now vs wait by backward ridge regression of paired binary awards. '
        'Evaluate all 53 previously inspected TT991 cases, leaving each entire source '
        'game out of the stopping fit. Also compare an intercept-only fit, every fixed '
        'deadline and the unattainable best per case. Use archived public observations '
        'to assemble each drive before invoking TT1020. No native or streak claims.',
        gate='Require exact TT995 field awards. To justify a live test, learned stopping '
        'must beat TT995 by 3, beat every fixed rule including intercept only, and '
        'keep original openings. No tuning if this fails.'))
    print(_hash(PLAN))


def features(x):
    """Public projected crossing and observed flight velocity, with an intercept."""
    _, lateral, height, vx, vy, vz = phase.Q.project(x)
    z = [lateral/.3, (height-1.1)/.15, vx, (vy+3.7)/.8, vz/1.5]
    return np.r_[1., np.clip(z, -3., 3.)]


class Stop:
    """Process threshold crossings once, including skips across several in one frame."""
    def __init__(self, weights):
        self.weights = weights
        self.index = 0
        self.trace = []
        self.choice = None

    def observe(self, j, x):
        if self.choice is not None:
            return True
        if j < 6 or x is None or x[4] >= -.85:
            return False
        tau = phase.remaining(x)
        while self.index < len(LEVELS) and (tau <= LEVELS[self.index] or j >= 20):
            i = self.index
            feature = features(x)
            self.trace.append((j, feature))
            if i == len(LEVELS)-1 or self.weights[i] @ feature > 0:
                self.choice = i
                return True
            self.index += 1
        return False


def train(features_by_level, awards):
    """Regress current award minus the return of the later fitted policy."""
    n, levels, d = features_by_level.shape
    assert awards.shape == (n, levels)
    weights = np.zeros((levels-1, d))
    later = awards[:, -1].astype(float)
    for i in reversed(range(levels-1)):
        x = features_by_level[:, i]
        advantage = awards[:, i] - later
        weights[i] = np.linalg.solve(x.T @ x + RIDGE*np.eye(d), x.T @ advantage)
        later = np.where(x @ weights[i] > 0, awards[:, i], later)
    return weights


def crossfit(keys, awards, groups):
    """Split by game. No held approach contributes a target or feature to its fit."""
    weights = np.empty((len(keys), keys.shape[1]-1, keys.shape[2]))
    for g in np.unique(groups):
        held = groups == g
        weights[held] = train(keys[~held], awards[~held])
    return weights


def stroke(m, ticks, weights):
    stop = Stop(weights)
    swing = field.U.R.G.Slow(m)
    tape = []
    for j, v in enumerate(ticks[6:38], 6):
        x = v['x']
        q, prev, ref = map(np.array, (v['q'], ticks[j-1]['q'], v['ref']))
        if swing.release is None and stop.observe(j, x):
            swing.release = j
            swing.drive = m.finish(x, q, prev, ref)
        # Asking for the free command at +6 suppresses the default +10 trigger.
        clock = 6 if swing.release is None and j < 20 else j
        tape.append(swing.command(clock, x, q, prev, ref, m.limits))
    return field.T.drive(m, ticks, 6, tape), stop


def fixed(i):
    w = np.zeros((len(LEVELS)-1, 6))
    if i < len(w):
        w[i, 0] = 1.
    return w


def collect(p, m):
    rows, drives, histories, keys = [], [], [], []
    for b in p['jobs']:
        pt = _read(Path(b['f']))['points'][b['j']]
        for c in b['cases']:
            w = pt['windows'][c['k']]
            ticks = w['ticks']
            assert field.T.project(w).tolist() == c['key']
            alternatives = [stroke(m, ticks, fixed(i)) for i in range(len(LEVELS))]
            last = alternatives[-1][1]
            assert len(last.trace) == len(LEVELS)
            keys.append([v for _, v in last.trace])
            release = [t for t, _ in last.trace]
            assert [s.choice for _, s in alternatives] == list(range(len(LEVELS)))
            drives.append([field.drive(m, w), *(d for d, _ in alternatives)])
            histories.append(ticks)
            rows.append(dict(game=Path(b['f']).stem, launch=pt['card']['id'],
                             leg=c['k'], original=c['paid'], release=release))
    return rows, np.array(drives), histories, np.array(keys)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    source = _read(field.PLAN)
    before = process_time()
    base = field.Y.motor('early')
    m = field.insert(base.early, *field.lessons(base, source['lessons']))
    rows, drives, histories, keys = collect(source, m)
    result = np.array(field.Fast.evaluate('tt991', drives, 1), int)
    np.testing.assert_array_equal(result[:, 0], np.array(_read(field.ROOT/'summary.json')['result'])[:, 2])
    original = np.array([r['original'] for r in rows], int)
    groups = np.array([r['game'] for r in rows])
    assert all(len(set(groups[[v['launch'] == r['launch'] for v in rows]])) == 1 for r in rows)
    prior, scores = result[:, 0], result[:, 1:]
    stats = dict(n=len(rows), games=len(set(groups)), original=int(original.sum()),
                 prior=int(prior.sum()), fixed=scores.sum(axis=0).tolist(),
                 oracle=int(scores.max(axis=1).sum()),
                 any_change=int((scores.min(axis=1) != scores.max(axis=1)).sum()),
                 prior_misses_reachable=int(((1-prior)*scores.max(axis=1)).sum()),
                 prior_wins_at_risk=int((prior*(1-scores.min(axis=1))).sum()))
    for name, x in [('constant', keys[:, :, :1]), ('learned', keys)]:
        fits = crossfit(x, scores, groups)
        decisions = []
        for i, (w, ticks) in enumerate(zip(fits, histories, strict=True)):
            weights = np.zeros_like(fixed(0))
            weights[:, :w.shape[1]] = w
            d, stop = stroke(m, ticks, weights)
            k = stop.choice
            np.testing.assert_array_equal(d, drives[i, k+1])
            decisions.append(k)
            rows[i][name] = k
            rows[i]['awards'] = result[i].tolist()
        y = scores[np.arange(len(rows)), decisions]
        stats[name] = dict(legal=int(y.sum()), saved=int((y*(1-prior)).sum()),
                           lost=int(((1-y)*prior).sum()),
                           lost_openings=int(((1-y)*original) @ np.array([not r['leg'] for r in rows])))
    t = stats['learned']
    stats['advance'] = (t['legal'] >= stats['prior'] + 3 and t['lost_openings'] == 0 and
                        t['legal'] > max(*stats['fixed'], stats['constant']['legal']))
    print(stats, flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), stats=stats, rows=rows,
                                    cpu=process_time()-before))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('design', 'run'))
    globals()[parser.parse_args().action]()
