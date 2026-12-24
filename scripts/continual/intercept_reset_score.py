"""CL911. Compare carried estimates and reacquisition after every arm fault."""
from pathlib import Path
import sys
from time import process_time
from . import intercept_reset as step, intercept_games_score as audit, intercept_reset_play as trial
from .intercept_reset import train, ROOT, live, _write, digest
from .intercept_games_score import review


def compare(carry, reset):
    d = [a-b for a, b in zip(carry['scores'], reset['scores'], strict=True)]
    net = sum(d)
    trimmed = net-max(0, max(d))
    return dict(net=net, without_best=trimmed, longer=sum(y>0 for y in d),
                shorter=sum(y<0 for y in d), deltas=d,
                passed=trimmed>0 and carry['median'] >= reset['median'] and carry['zeros'] <= reset['zeros'])


def run():
    from scripts.experimental import tt1188_switch_witness as w
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__), Path(step.__file__), Path(audit.__file__), Path(trial.__file__),
             Path(review.__file__), Path(w.__file__)}
    source = train.load(live.ROOT/'results.json', files)
    screen = train.load(ROOT/'screen.json.gz', files)
    cpu = screen['cpu']
    groups = {}
    for role in {r['match'] for r in screen['rows'] if r['match']} | {'carry'}:
        groups[role] = review.verify(live.ROOT, role, live.ROLES.index(role), files)[0]
    fresh = {}
    need = [r['i'] for r in screen['rows'] if not r['match']]
    for slot in range(min(4, len(need))):
        data = train.load(ROOT/f'new-{slot}.json.gz', files)
        cpu += data['cpu']
        assert [r['i'] for r in data['rows']] == need[slot::4]
        for r in data['rows']:
            g = fresh[r['i']] = r['game']
            assert g['returns'] == len(g['requests'])-1
            assert g['points'][-1]['reason'] == 'arm_fault'
            for p, record in zip(g['points'], r['proof'], strict=True):
                assert record['events'] == w.digest_json(p['events'])
                assert record['placements'] == w.digest_json(p['placements'])
                assert record['count']['closing'] == p['closing_count']
    games = []
    for i, row in enumerate(screen['rows']):
        assert row['i'] == i
        if row['match']:
            g = dict(groups[row['match']][i], requests=row['requests'], history=row['history'])
        else:
            g = fresh[i]
        at = review.checks.earlier.first(g, groups['carry'][i])
        assert (list(at[:2]) if at is not None else None) == row['diff']['carry']
        games.append(g)
    assert len(games) == 24
    offers = review.feedback(games, 'reset')
    stats = review.summary(games)
    stats['motion'] = audit.motion(games)
    paired = compare(source['stats']['carry'], stats)
    print(stats['scores'], stats['total'], stats['median'], stats['zeros'], stats['max'], paired)
    _write(ROOT/'results.json', dict(stats=stats, offers=offers, fresh=need, comparison=paired,
        cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run()
