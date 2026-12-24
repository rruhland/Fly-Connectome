"""CL858. Audit replays and score active retention after desk experience."""
from collections import Counter
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import desk_return as job, motion_quality as motion


def recount(game, source_ids):
    score = 0
    for i, p in enumerate(game['points']):
        assert p['card']['id'] not in source_ids
        assert p['opening_count'] == score
        assert (p['reason'] == 'arm_fault') == (i == len(game['points']) - 1)
        waiting = False
        paid = 0
        for event in p['events']:
            if event.get('side') != 1:
                continue
            if event['kind'] == 'contact':
                waiting = True
            if event['kind'] == 'legal_return' and waiting:
                paid += 1
                waiting = False
        assert paid == sum(v['near_landed'] for v in p['placements']['delivered'])
        score += paid
        assert p['closing_count'] == score
    assert score == game['returns']


def movement(games):
    positions, references, holds = [], [], []
    for g in games:
        for p in g['points']:
            q, ref = np.degrees(np.array([(o[2], o[3]) for o in p['obs']])).transpose(1, 0, 2)
            time = np.arange(len(q))/60
            positions.append(motion.score(time, q, motion.AXES)['arm'])
            references.append(motion.score(time, ref, motion.AXES)['arm'])
            holds.extend(motion.holds(time, ref, q, motion.AXES))

    def aggregate(rows):
        return dict(points=len(rows), active_s=sum(r['active_s'] for r in rows),
                    reversals_per_s=sum(r['reversals'] for r in rows)/sum(r['active_s'] for r in rows),
                    **{k: float(np.median([r[k] for r in rows if r[k] is not None]))
                       for k in ('jerk_per_speed', 'speed')})

    return dict(position=aggregate(positions), reference=aggregate(references),
                holds=len(holds), travel_deg=sum(r['path_deg'] for r in holds),
                excess_deg=sum(r['excess_deg'] for r in holds),
                turning=dict(Counter(r['axis'] for r in holds if r['reversals'])))


def openings(games):
    """Compare 30 intervals from the first request, never cross a new feed."""
    out = []
    for game in games:
        r = game['requests'][0]
        offset = r['tick']
        for p in game['points']:
            if offset < len(p['obs']):
                break
            offset -= len(p['obs'])
        rows = p['obs'][offset:offset+31]
        assert len(rows) == 31 and r['recovery'] - r['tick'] >= 30
        window = dict(tick=r['tick'], card=p['card']['id'])
        for signal, column in [('position', 2), ('reference', 3)]:
            x = np.degrees([v[column] for v in rows])
            data = motion.score(np.arange(31)/60, x, motion.AXES)
            window[signal] = {k: data['arm'][k] for k in ('speed', 'jerk_per_speed', 'reversals')}
            window[signal]['turns'] = [data[k]['reversals'] for k in motion.AXES]
        out.append(window)
    return out


def decide(summary, contrasts):
    base = summary['baseline']
    retained = {k: v['total'] >= .8*base['total'] and v['median'] >= base['median']
                and v['zeros'] <= base['zeros'] for k, v in summary.items() if k != 'baseline'}
    for comparison in contrasts.values():
        deltas = [r['delta'] for r in comparison['rows']]
        comparison.update(wins=sum(d > 0 for d in deltas), losses=sum(d < 0 for d in deltas))
        comparison['passed'] = (sum(deltas) >= 4 and comparison['wins'] >= 2
                                and comparison['without_best'] > 0 and not comparison['opening_losses'])
    transfer = retained['clock'] and all(contrasts[k]['passed'] for k in ('baseline', 'confidence'))
    return dict(retained=retained, transfer=transfer)


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker, digest
    begin = process_time()
    state = worker._read(job.STATE)
    assert {k: v for k, v in state.items() if k != 'cpu'} == job.acquire()
    original = job.ORIGINAL.parent/'baseline/live-0.json.gz'
    files = {Path(__file__), Path(job.__file__), job.STATE, job.ORIGINAL, original,
             Path(motion.__file__), Path(job.job.__file__)}
    games, cpu = audit.verify(job.ROOT, job.ROLES, live, files, 8, live.panel.ALLOCATION)
    for g, h in zip(games['baseline'], worker._read(original)['games'], strict=True):
        for p, q in zip(g['points'], h['points'], strict=True):
            assert all(p[k] == q[k] for k in ('actions', 'events', 'placements'))
    for runs in games.values():
        audit.proof.count(runs, 'carry')
        for game in runs:
            recount(game, state['ids'])
    results = audit.assess(games, 'clock')
    assert results['summary']['baseline']['scores'] == [2, 1, 3, 1, 1, 2, 2, 4]
    decision = decide(**results)
    print(decision)
    results['native_vs_baseline'] = audit.compare(games['native'], games['baseline'])
    results['movement'] = {k: movement(v) for k, v in games.items()}
    results['openings'] = {k: openings(v) for k, v in games.items()}
    assert len({tuple((r['tick'], r['card']) for r in rows) for rows in results['openings'].values()}) == 1
    worker._write(job.ROOT/'results.json', dict(
        **results, **decision, labels=state['labels'], cpu=cpu+state['cpu']+process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
