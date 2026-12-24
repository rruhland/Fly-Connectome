"""CL859. Check native returns and movement after command residualization."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import motion_residual as job, desk_return_score as check


def aggregate(rows, signal):
    return dict(speed=float(np.median([r[signal]['speed'] for r in rows])),
                jerk_per_speed=float(np.median([r[signal]['jerk_per_speed'] for r in rows])),
                turns=np.sum([r[signal]['turns'] for r in rows], axis=0).tolist(),
                reversals=sum(r[signal]['reversals'] for r in rows))


def retention(score, ref, actual, original):
    return dict(play=score['median'] >= ref['median'] and score['zeros'] <= ref['zeros']
                and score['total'] >= .8*ref['total'],
                speed=actual['speed'] >= .90*original['speed'],
                jerk=actual['jerk_per_speed'] <= 1.10*original['jerk_per_speed'],
                reversals=actual['reversals'] <= original['reversals']+2)


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker, digest
    begin = process_time()
    state = worker._read(job.STATE)
    assert {k: v for k, v in state.items() if k != 'cpu'} == job.acquire()
    source = job.desk.ROOT/'results.json'
    files = {Path(__file__), Path(job.__file__), job.STATE, source, Path(check.__file__),
             Path(check.motion.__file__), Path(job.desk.job.__file__)}
    reference = worker._read(source)
    assert all(digest(k) == v for k, v in reference['pins'].items())
    old, _ = audit.verify(job.desk.ROOT, job.desk.ROLES, live, files, 8, live.panel.ALLOCATION)
    new, cpu = audit.verify(job.ROOT, job.ROLES, live, files, 8, live.panel.ALLOCATION)
    games = dict(baseline=old['baseline'], native=old['native'], **new)
    for runs in games.values():
        audit.proof.count(runs, 'carry')
        for game in runs:
            check.recount(game, state['ids'])
    results = audit.assess(games, 'residual')
    openings = {k: check.openings(v) for k, v in games.items()}
    assert len({tuple((r['tick'], r['card']) for r in rows) for rows in openings.values()}) == 1
    for k in ('baseline', 'native'):
        assert openings[k] == reference['openings'][k]
    for signal in ('position', 'reference'):
        results[signal] = {k: aggregate(rows, signal) for k, rows in openings.items()}
    scores, positions = results['summary'], results['position']
    tests = {}
    for k in games:
        tests[k] = retention(scores[k], scores['baseline'], positions[k], positions['baseline'])
        print(k, tests[k], positions[k], results['reference'][k]['reversals'])
    for comparison in results['contrasts'].values():
        d = [r['delta'] for r in comparison['rows']]
        comparison.update(wins=sum(x > 0 for x in d), losses=sum(x < 0 for x in d))
        comparison['passed'] = (sum(d) >= 4 and comparison['wins'] >= 2
                                and comparison['without_best'] > 0)
    passed = (all(tests['residual'].values()) and
              all(results['contrasts'][k]['passed'] for k in ('baseline', 'rotated', 'confidence')))
    results['movement'] = {k: check.movement(v) for k, v in games.items()}
    results['cpu'] = cpu+state['cpu']+process_time()-begin
    print('passed', passed, results['cpu'])
    worker._write(job.ROOT/'results.json', dict(
        **results, passed=passed, tests=tests, openings=openings,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
