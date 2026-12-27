"""CL1819. Follow the first divergence to its next placement, then test scalar exchange."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from . import rally_advance_score as score
from .rally_advance_score import (ROOT, OUT, RESULT, ROLES, play, reference, read, cpu, pins,
                                  digest, replay)

PLAN = ROOT/'FOLLOWUP.md'
OUTPUT = ROOT/'placement.json'


def trace(game, base, row):
    if row['first'] is None:
        return None
    t = row['first']
    for a, b in zip(game['points'], base['points']):
        if t < len(a['actions']):
            break
        t -= len(a['actions'])
    leg = row['leg']
    start, end = row['interval']
    assert start == t
    err = np.subtract(a['actions'][start:end], b['actions'][start:end])
    d = np.array([np.subtract(u[2:], v[2:]) for u, v in
                  zip(a['obs'][start:end], b['obs'][start:end], strict=True)])
    out = dict(start=t, leg=leg, cause=row['source'], peak_command=float(abs(err).max()),
               peak_q=float(abs(d[:, 0]).max()), peak_ref=float(abs(d[:, 1]).max()),
               won=row['wins'], delta=row['delta'])
    if all(row['wins']) and min(a['offers'], b['offers']) > leg+1:
        x, y = [p['placements']['delivered'][leg+1] for p in (a, b)]
        other = np.subtract(x['near_bounce']['ball'], y['near_bounce']['ball'])
        out.update(next_won=[bool(p['near_landed']) for p in (x, y)],
                   next_delta=float(np.linalg.norm(other[:2])), same_target=x['target'] == y['target'])
    return out


def swap(agent, state, games, ready, i, tick):
    """Offer both complete public tapes to a swapped reader. No extrapolation."""
    result = {}
    for key, game in games.items():
        a = play.start(agent, i)
        a.player.gain, a.player.memory.n = deepcopy(state)
        mismatch = replay.reissue(a, game, ready)
        result[key] = dict(first=mismatch, matched_first=mismatch is None or mismatch > tick,
                           full=mismatch is None, returns=game['returns'] if mismatch is None else None)
    return result


def run():
    from . import intercept_games as study
    records = read(OUT)
    data = json.loads(RESULT.read_bytes())
    assert all(digest(k) == v for k, v in data['pins'].items())
    files = {RESULT, PLAN, Path(__file__), *map(Path, data['pins'])}
    ready = records['ready']
    old = read(reference.screen.PRACTICE)['games']
    rows = []
    with study.context():
        players = {'fixed': reference.player('fixed', old)}
        players.update({r: play.player(r, old) for r in ROLES})
        for i in range(data['n']):
            games = dict(fixed=read(reference.path('fixed', i))['game'])
            stages = records['rows'][i*len(ROLES):(i+1)*len(ROLES)]
            for d in stages:
                key = d['source']
                game = (read(reference.path(key, i))['game'] if key in play.BASELINES
                        else read(ROOT/f'{key}.json.gz'))
                games[d['role']] = dict(game, requests=d['requests'], history=d['after']['lessons'])
            for role in ROLES:
                first = data['effects'][role]['fixed']['rows'][i]
                detail = trace(games[role], games['fixed'], first)
                if detail is None:
                    continue
                entry = dict(i=i, role=role, **detail)
                if detail['cause'] == 'scalar':
                    assert first['k'] == 4
                    entry['swap'] = {}
                    for actor, donor in ((role, 'fixed'), ('fixed', role)):
                        p = players[donor].player
                        state = p.gain, p.memory.n
                        pair = dict(own=games[actor], other=games[donor])
                        entry['swap'][actor] = swap(players[actor], state, pair, ready, i, first['first'])
                rows.append(entry)
            for role, agent in players.items():
                agent.begin((-1, 1)[i % 2])
                assert replay.reissue(agent, games[role], ready) is None
                assert games[role]['requests'] == agent.requests
    results = {}
    for role in ROLES:
        summary = results[role] = {}
        for cause in ('scalar', 'revision'):
            selected = [r for r in rows if r['role'] == role and r['cause'] == cause]
            later = [r for r in selected if 'next_delta' in r]
            if not selected:
                continue
            group = dict(n=len(selected), same_win=len(later),
                         same_target=sum(r['same_target'] for r in later),
                         later_won=sum(r['next_won'][0] for r in later),
                         reference_won=sum(r['next_won'][1] for r in later),
                         net=sum(r['delta'] for r in selected))
            for name in ('peak_command', 'peak_q', 'peak_ref', 'next_delta'):
                values = [r[name] for r in selected if name in r]
                if values:
                    group[name] = np.percentile(values, [0, 50, 100]).tolist()
            if cause == 'scalar':
                group['exchange'] = {}
                for actor in (role, 'fixed'):
                    checks = [r['swap'][actor]['other'] for r in selected]
                    group['exchange'][actor] = dict(first=sum(c['matched_first'] for c in checks),
                                                     full=sum(c['full'] for c in checks))
            summary[cause] = group
    return dict(rows=rows, results=results, pins=pins(files), cpu=cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    data = run()
    with OUTPUT.open('x') as f:
        json.dump(data, f, allow_nan=False)
        f.write('\n')
    print(data['results'], cpu())
