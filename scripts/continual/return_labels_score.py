"""CL710. Check persistence, verified game histories and the transfer decision."""
from pathlib import Path
import sys
from time import process_time
from . import return_labels as job


def decide(summary, contrasts):
    full, base = summary['full'], summary['baseline']
    retained = (full['total'] >= .8*base['total'] and full['zeros'] <= base['zeros']
                and full['median'] >= base['median'])
    for comparison in contrasts.values():
        deltas = [r['delta'] for r in comparison['rows']]
        comparison.update(wins=sum(d > 0 for d in deltas), losses=sum(d < 0 for d in deltas))
    passed = retained and all(v['passed'] and not v['opening_losses'] for v in contrasts.values())
    return dict(retained=bool(retained), transfer=bool(passed))


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker, digest
    begin = process_time()
    state = worker._read(job.STATE)
    assert {k: v for k, v in state.items() if k != 'cpu'} == job.acquire()
    files = {Path(__file__), Path(job.__file__), job.STATE}
    games, cpu = audit.verify(job.ROOT, job.ROLES, live, files, job.N, live.panel.ALLOCATION)
    for runs in games.values():
        audit.proof.count(runs, 'carry')
        for game in runs:
            score = 0
            for p in game['points']:
                assert p['card']['id'] not in state['ids']
                assert p['opening_count'] == score
                # The initial feed has a legal landing on side -1 but earns no return.
                waiting = False
                paid = 0
                for event in p['events']:
                    if event.get('side') == 1:
                        if event['kind'] == 'contact':
                            waiting = True
                        if event['kind'] == 'legal_return' and waiting:
                            paid += 1
                            waiting = False
                assert paid == sum(v['near_landed'] for v in p['placements']['delivered'])
                score += paid
                assert p['closing_count'] == score
            assert score == game['returns']
    results = audit.assess(games, 'full')
    decision = decide(**results)
    print(decision)
    worker._write(job.ROOT/'results.json', dict(**results, **decision, cpu=cpu+state['cpu']+process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
