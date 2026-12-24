"""CL874. Test specificity of precision and the effect of continued learning."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import precision_return as job, equal_action_score as previous

check = previous.check


def openings(games, intervals=30):
    """Fixed window including any recovery motion. Only the first feed is needed here."""
    out = []
    for game in games:
        request = game['requests'][0]
        t = request['tick']
        point = game['points'][0]
        rows = point['obs'][t:t+intervals+1]
        assert len(rows) == intervals+1
        recovery = request['recovery']-t
        window = dict(tick=t, card=point['card']['id'])
        for signal, column in [('position', 2), ('reference', 3)]:
            x = np.degrees([r[column] for r in rows])
            motion = check.motion.score(np.arange(intervals+1)/60, x, check.motion.AXES)
            window[signal] = {k: motion['arm'][k] for k in ('speed', 'jerk_per_speed', 'reversals')}
            window[signal]['turns'] = [motion[k]['reversals'] for k in check.motion.AXES]
        if recovery >= intervals == 30:
            assert window == check.openings([game])[0]
        out.append(dict(**window, recovery=recovery))
    return out


def assess(results):
    # Apply the same movement and performance gates with precision as the candidate.
    view = {k: dict(v, paired=v['precision']) for k, v in results.items()
            if k in ('summary', 'position', 'movement')}
    decision = previous.assess(dict(**view, contrasts=results['contrasts']))
    assert decision['tests'].pop('paired') == decision['tests']['precision']
    return decision


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker, digest
    start = process_time()
    files = {Path(m.__file__) for m in (job, previous, check, check.motion, previous.prior, job.source)}
    files.update((Path(__file__), job.source.STATE, job.source.table.ORIGINAL))
    state = worker._read(job.source.STATE)
    roster = live.panel.ALLOCATION
    deck = worker._read(roster)['deck']
    cards = deck['assessment'][job.OFFSET:job.OFFSET+job.N]
    games, cpu = audit.verify(job.ROOT, job.ROLES, live, files, job.N, roster)
    first = {}
    for role, runs in games.items():
        audit.proof.count(runs, 'frozen' if role == 'frozen' else 'carry')
        assert [g['points'][0]['card'] for g in runs] == cards
        for g in runs:
            check.recount(g, state['ids'])
        tick = runs[0]['requests'][0]['tick']
        actions = [u for p in runs[0]['points'] for u in p['actions']]
        first[role] = (tick, actions[tick])
    assert all(item == first['baseline'] for item in first.values())
    d = audit.assess(games, 'precision')
    d['first'] = first
    d['updating'] = audit.compare(games['baseline'], games['frozen'])
    d['openings'] = {k: openings(v) for k, v in games.items()}
    n = min(r['recovery'] for rows in d['openings'].values() for r in rows)
    assert n == 29
    d['before_recovery'] = {k: previous.prior.aggregate(openings(v, n), 'position')
                            for k, v in games.items()}
    assert len({tuple((r['tick'], r['card']) for r in rows) for rows in d['openings'].values()}) == 1
    for field in ('position', 'reference'):
        d[field] = {k: previous.prior.aggregate(v, field) for k, v in d['openings'].items()}
    d['movement'] = {k: check.movement(v) for k, v in games.items()}
    d.update(assess(d))
    for k in games:
        print(k, d['tests'][k], d['position'][k], d['movement'][k]['position']['reversals_per_s'])
    d['cpu'] = cpu + process_time()-start
    print('Passed', d['passed'], 'CPU', d['cpu'])
    worker._write(job.ROOT/'results.json', dict(
        **d, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
