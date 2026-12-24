"""CL910. One approach of evidence with fixed, reset and supplied controls."""
from pathlib import Path
from time import process_time

import numpy as np

from . import travel_calibration as study
from .travel_calibration import ROOT, worker, load, digest

ROLES = ('stock', 'reduced', 'supplied', 'reset', 'carry')


def identify(centers, bank, x):
    d = np.sum((centers[:, bank] - np.asarray(x))**2, axis=1)
    return int(d.argmin())


def play(rows, centers, reverse, role):
    if role not in ROLES:
        raise ValueError(role)
    previous = None
    log = []
    for r in rows:
        game = r['game']-8
        load = (game//4 + int(reverse)) % 2
        opening = r['leg'] == 0
        switch = opening and game in (4, 8, 12)
        if role == 'supplied':
            choice = load
        elif role in ('stock', 'reduced'):
            choice = int(role == 'reduced')
        else:
            choice = 0 if previous is None or (opening and role == 'reset') else previous
        # The schedule indexes the simulated response. Only the measured
        # feature and the just-used movement bank inform the next choice.
        previous = identify(centers, choice, r['x'][load][choice])
        win, stable = r['wins'][load][choice]
        log.append(dict(game=game, leg=r['leg'], id=r['id'], reverse=reverse, load=load, choice=choice,
                        switch=switch, opening=opening, restored=game >= 4 and load == 0,
                        win=win, stable=stable, predicted=previous))
    return log


def counts(log):
    return dict(n=len(log), legal=sum(r['win'] for r in log), stable=sum(r['stable'] for r in log),
                chosen=sum(r['choice'] == r['load'] for r in log),
                identified=sum(r['predicted'] == r['load'] for r in log))


def evaluate(rows):
    training = [r for r in rows if r['game'] < 8]
    test = [r for r in rows if r['game'] >= 8]
    assert {r['id'] for r in training}.isdisjoint(r['id'] for r in test)
    centers = np.mean([r['x'] for r in training], axis=0)
    stats, logs = {}, {}
    for k in ROLES:
        logs[k] = log = [r for reverse in (False, True) for r in play(test, centers, reverse, k)]
        stats[k] = dict(full=counts(log), weak=counts([r for r in log if r['load']]),
                        normal=counts([r for r in log if not r['load']]),
                        **{sub: counts([r for r in log if r[sub]]) for sub in ('opening', 'restored', 'switch')})
    def gain(a, b, field):
        return stats[a]['full'][field] - stats[b]['full'][field]
    opportunity = all(gain('supplied', b, 'legal') >= 4 and gain('supplied', b, 'stable') >= 3
                      for b in ('stock', 'reduced'))
    useful = (all(gain('carry', b, field) > 0 for b in ('stock', 'reduced', 'reset')
                  for field in ('legal', 'stable'))
              and stats['carry']['restored']['legal'] >= stats['reset']['restored']['legal'])
    return dict(n_train=len(training), n_test=len(test), centers=centers.tolist(), stats=stats,
                logs=logs, opportunity=opportunity, useful=useful)


def run():
    start = process_time()
    files = {Path(__file__), Path(study.__file__)}
    data = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    rows = sorted([r for d in data for r in d['rows']], key=lambda r: (r['game'], r['leg']))
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 93
    assert {r['game'] for r in rows} == set(range(24))
    for r in rows:
        for load_index in range(2):
            for k, u in enumerate(r['u']):
                x = study.feature(np.array(r['q'][load_index][k]), np.array(u), np.asarray(r['stride']))
                np.testing.assert_array_equal(x, r['x'][load_index][k])
    report = evaluate(rows)
    print(report['opportunity'], report['useful'])
    for name, record in report['stats'].items():
        print(name, record['full'], record['opening'], record['switch'])
    worker._write(ROOT/'results.json', dict(report, cpu=sum(d['cpu'] for d in data)+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run()
