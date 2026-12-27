"""CL1777. Continue a capped roster from the exact signed preceding labels."""
from itertools import islice
import numpy as np
import gzip
import json
from pathlib import Path
import sys

from . import rally_reuse_native as job
from .rally_reuse_native import policy, ROOT, cpu, digest, pins, read, screen

PLAN = ROOT/'EXTENSION.md'
LOCK = '757f2a0ccd0b5289c7f67233f2b69b4c93d055f67016c0ed75fe97f761df59f0'
OUT = ROOT/'extension.json.gz'


def load():
    data = read(job.OUT)
    assert digest(PLAN) == LOCK
    data['cutoff'] = data['blocked']
    data['extension_cpu'] = 0.
    files = {PLAN, Path(__file__), job.OUT}
    if OUT.exists():
        extension = read(OUT)
        assert extension['pins'][str(job.OUT)] == digest(job.OUT)
        assert all(digest(k) == v for k, v in extension['pins'].items())
        assert data['blocked'] and not data['branches'].keys() & extension['branches'].keys()
        data['branches'].update(extension['branches'])
        data['rows'].extend(extension['rows'])
        data['n'] = len(data['rows'])
        data['blocked'] = extension['blocked']
        data['extension_cpu'] = extension['cpu']
        files.add(OUT)
    return data, files


def resume(prior, rows):
    memories = {role: policy.Timing(prior, role) for role in (*job.MAIN, 'reset')}
    for row in rows:
        m = memories[row['role']]
        m.start()
        for item in row['lessons']:
            guess = m.choose(item['packet'])
            assert guess.tolist() == item['expected'] and m.early(guess) == item['early']
            m.observe(item['packet'], np.array(item['target']))
        assert len(m.pairs) == row['n']
    return memories


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    data, files = load()
    assert all(digest(p) == h for p, h in data['pins'].items())
    if data['blocked'] is None:
        assert data['n'] == len(list(job.assignments()))
        print('Already complete')
        return
    from . import intercept_games as study, pace_games as pace, recovery_forks as forks
    from . import forecast_competition_native as arena, forecast_competition as replay

    histories = {k: read(p)['games'] for k, p in job.HISTORY.items()}
    keep = read(screen.PRACTICE)['games']
    rows, branches = [], {}
    with arena.native(study, files) as (template, ready, play):
        assert ready == data['ready']
        bank = template.player.acquired
        priors = resume(policy.practice(keep, bank), data['rows'])
        practice = pace.practice(keep, bank)
        locked = pins(files)

        def save(blocked=None):
            extra = dict(rows=rows, branches=branches, pins=locked, cpu=cpu(), blocked=blocked)
            raw = json.dumps(extra, separators=(',', ':'), allow_nan=False).encode()
            with OUT.open('xb') as f:
                f.write(gzip.compress(raw, mtime=0, compresslevel=3))

        for panel, i, role in islice(job.assignments(), data['n'], None):
            if not rows:
                assert data['blocked'][:3] == [panel, i, role]
            games = histories[panel]
            name = f'{panel}-{i}-'
            available = dict(stock=games[i])
            for prior_games in (data['branches'], branches):
                available.update({k: v for k, v in prior_games.items() if k.startswith(name)})
            first = None
            for key, g in available.items():
                agent = job.make(template, games, i, priors[role], practice, pace, forks)
                diff = replay.reissue(agent, g, ready)
                if key == 'stock':
                    first = diff
                if diff is None:
                    break
            else:
                if cpu() >= 182:
                    return save([panel, i, role, 'launch'])
                key = name+role
                agent = job.make(template, games, i, priors[role], practice, pace, forks)
                try:
                    g = play(agent, panel, i)
                except TimeoutError:
                    return save([panel, i, role, 'incomplete'])
                branches[key] = g
                assert all(a['card'] == b['card'] and a['shot'] == b['shot']
                           for a, b in zip(g['points'], games[i]['points']))
            if first is not None:
                replay.check_prefix(games[i], g, first)
            priors[role] = agent.player.timing
            rows.append(dict(panel=panel, i=i, role=role, source=key, first=first,
                             lessons=job.offered(agent), n=len(priors[role].pairs)))
            print(panel, i, role, key, g['returns'], round(cpu(), 2), flush=True)
        save()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
