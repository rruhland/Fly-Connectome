"""CL1777. Check each public controller from its own history, then repeat physics."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_reuse_score as report
from .rally_reuse_score import ROOT, policy, job, screen
from .rally_reuse_native import cpu, digest, read

OUTPUT = ROOT/'replay.json'
LOCK = '2b7ab4fe77d8b2730912c64c66b9fefb60ddacb08de69bdf65e7820afe56f6af'


def order(games, records, branches):
    """Stable priorities. Preserve native generation order inside a tier."""
    rank = {}
    for key, group in games.items():
        differ = 'fixed' in group and report.compare(group['update'], group['fixed'])['first'] is not None
        for k in group:
            if k == 'original':
                continue
            src = records[key, k]['source']
            if src == 'stock':
                continue
            direct = report.compare(group[k], group['original'])['direct']
            tier = 0 if differ and k in job.MAIN else 1 if direct else 2
            rank[src] = min(rank.get(src, 2), tier)
    assert set(rank) == set(branches)
    return sorted(branches, key=rank.get)


def reissue(data, games, template, pace, forks, replay):
    old = read(screen.PRACTICE)['games']
    history = {k: read(path)['games'] for k, path in job.HISTORY.items()}
    bank = template.player.acquired
    practice = pace.practice(old, bank)
    labels = policy.practice(old, bank)
    timing = {k: policy.Timing(labels, k) for k in (*job.MAIN, 'reset')}
    actions = dict(original=0, update=0, fixed=0, reset=0)
    commands = set()
    for row in data['rows']:
        panel, i, k = row['panel'], row['i'], row['role']
        source = history[panel]
        if (panel, i) not in commands:
            baseline = deepcopy(template, memo={id(bank): bank})
            forks.restore(baseline, source, i)
            assert replay.reissue(baseline, source[i], data['ready']) is None
            actions['original'] += sum(len(p['obs']) for p in source[i]['points'])
            commands.add((panel, i))
        agent = job.make(template, source, i, timing[k], practice, pace, forks)
        g = games[panel, i][k]
        assert replay.reissue(agent, g, data['ready']) is None
        assert job.offered(agent) == row['lessons']
        if row['source'] == f'{panel}-{i}-{k}':
            assert agent.requests == g['requests']
        assert len(agent.player.timing.pairs) == row['n']
        timing[k] = agent.player.timing
        actions[k] += sum(len(p['obs']) for p in g['points'])
    return actions


def main():
    assert digest(ROOT/'AUDIT.md') == LOCK
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
    from . import intercept_games as study, pace_games as pace, recovery_forks as forks
    from . import forecast_competition as replay, grip_play_replay as verify

    data, raw_files = report.complete.load()
    budget = min(410., 970.-data["cpu"]-data["extension_cpu"])
    assert all(digest(k) == v for k, v in data['pins'].items())
    games, records = report.integrate(data)
    sequence = order(games, records, data['branches'])
    with study.context():
        counts = reissue(data, games, study.game.player(None, 'carry'), pace, forks, replay)
    files = {*raw_files, ROOT/'AUDIT.md', Path(__file__), Path(report.__file__), Path(verify.__file__),
             Path(witness.__file__), Path(replay.__file__), Path(far.__file__)}
    out = dict(pins=screen.pins(files), commands=counts, schedule=sequence, proofs={}, budget=budget)
    print('commands', counts, 'cpu', cpu(), flush=True)
    stock = study.game.game.cap.opening
    with (stock.live.base.stand.arena_context(), witness.G.S.C.speed.fast_court(),
          witness.W.court(data['ready']) as (arena, _), patch.object(witness.N, 'S', far),
          witness.N.course(arena), witness.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        execute = arena.exchange

        def bounded(*args, **kwargs):
            if cpu() > budget-1:
                raise TimeoutError
            return execute(*args, **kwargs)

        with patch.object(arena, 'exchange', bounded):
            for key in sequence:
                game = data['branches'][key]
                if cpu() > budget-2:
                    out['blocked'] = key
                    break
                try:
                    proof = verify.repeat(witness, arena, game)
                except TimeoutError:
                    out['blocked'] = key
                    break
                out['proofs'][key] = [{k: p[k] for k in ('steps', 'count', 'contacts', 'events', 'placements')}
                                      for p in proof]
                print(key, game['returns'], round(cpu(), 2), flush=True)
    out['cpu'] = cpu()
    with OUTPUT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
