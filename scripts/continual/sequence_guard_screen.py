"""CL1930. Audit the firing rule before any changed native game."""
import json
from pathlib import Path

from . import sequence_guard as gate, reach_tolerance_panel as practice, fresh_effort as base
from .fresh_effort import pins, digest, read, cpu

ROOT = Path('artifacts/cl1930_sequence_guard')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '68a021b96da87c31c1eab78ec894fa15c61ed7495a35d2a37777b8ea90c3928b'
OUT = ROOT/'screen.json'
ARCHIVES = {909: base.screen.PRACTICE, **base.screen.HISTORY}


def learn(files):
    assert digest(PLAN) == LOCK
    files.update([PLAN, Path(__file__), Path(base.__file__), Path(gate.__file__)])
    cases, build, _ = practice.teach(files)
    lessons = []
    for case in cases.values():
        start = case[2]
        lessons.append(gate.signature(case[6]['obs'][start+1-gate.WINDOW:start+1]))
    return lessons, build, list(cases)


def audit(games, lessons, origins, historical):
    rows = []
    for i, game in enumerate(games):
        obs = [o for p in game['points'] for o in p['obs']]
        for j, req in enumerate(game['requests'], 1):
            if 'recovery' not in req or req['recovery']+4 >= len(obs):
                continue
            t = req['recovery']+4
            scores = gate.compare(gate.signature(obs[t+1-gate.WINDOW:t+1]), lessons)
            original = origins.index(i) if historical and i in origins and j == game['returns'] else None
            flags = {name: gate.select(scores, name) for name in ('all', 'movement', 'flight', 'broad')}
            flags.update(tight=gate.select(scores, radius=.5), loose=gate.select(scores, radius=2.),
                         withheld=gate.select(scores, omit=original))
            rows.append(dict(i=i, j=j, t=t, taught=original, earlier_win=j < game['returns'],
                             scores=scores, flags=flags))
    return rows


def run():
    files = set()
    lessons, _, origins = learn(files)
    paths = [base.path('fixed', i) for i in range(24)]
    files.update([*paths, *ARCHIVES.values()])
    current = [read(p)['game'] for p in paths]
    rows = {1790: audit(current, lessons, origins, True)}
    for panel, path in ARCHIVES.items():
        rows[panel] = audit(read(path)['games'], lessons, origins, False)
    for key, cases in rows.items():
        print(key, len(cases), {k: [sum(r['flags'][k] is not None and (r['earlier_win'] or not won)
                                       for r in cases) for won in (False, True)] for k in cases[0]['flags']})
    accepted = [r for r in rows[1790] if r['flags']['all'] is not None]
    print([(r['i'], r['j'], r['t'], r['flags']['all']) for r in accepted])
    advance = any(r['taught'] == r['flags']['all'] for r in accepted)
    with OUT.open('x') as f:
        json.dump(dict(rows=rows, origins=origins, advance=advance, pins=pins(files), cpu=cpu()), f)
        f.write('\n')


if __name__ == '__main__':
    run()
