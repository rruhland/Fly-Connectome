"""CL1741. Compare timing sensitivity and failed openings for two rosters."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import readiness_margin as replay, mixed_timing as fresh
from .readiness_margin import sim, timing, fork, repeat_cause, score
from .mixed_timing import pilot, setup

ROOT = Path('artifacts/cl1741_timing_margin')


def grant(r):
    start = next((t['i'] for t in r['trace'] if t['started']), None)
    stop = next((t['i'] for t in r['trace'] if t['stopped']), None)
    event = next((d['gate'] for d in r['detections'] if d['gate']['allowed']
                  and d['gate']['evidence']), None)
    return dict(start=start, stop=stop, grant=event,
                verified=any(t['obs']['allowed'] for t in r['trace']))


def onset(a, b):
    """Report first changed target including preparation and the first changed active command."""
    def first(x, y):
        return next((i for i, (u, v) in enumerate(zip(x, y, strict=True))
                     if u['issued'] != v['issued']), None)
    return dict(preparation=first(a['prefix']['prep'], b['prefix']['prep']),
                play=first(a['trace'], b['trace']))


def block(roster, files, cache, films, solve, plane):
    actors = {m: setup if roster is pilot and m in ('prior', 'adapt') else roster
              for m in roster.MODES}
    for g in range(4):
        rows, histories = {}, {}
        for k, runner in actors.items():
            files.extend([runner.ROOT/f'cost-{k}-{g}.json', runner.path(g, k)])
            rows[k] = score.read(runner.path(g, k))[:-1]
            if runner is setup:
                histories[k] = [r[k]['film'] for r in cache[g*6:g*6+6]]
            else:
                with patch.object(replay, 'roster', roster), patch.dict(replay.MODES, actors):
                    histories[k] = replay.capture(g, k)
        for j in range(6):
            a = rows['prior'][j]
            item = dict(seed=a['seed'], group=g, offer=j, level=a['level'])
            for k, h in histories.items():
                r, film = rows[k][j], h[j]
                assert item['seed'] == r['seed'] == film['seed']
                grade = replay.judge(solve, plane, film, r)
                early = grant(r)
                if early['start'] is None:
                    assert grade['hits'][6] == 0
                item[k] = dict(**grade, **early, onset=onset(a, r), film=film)
                if roster is pilot and k in ('clock', 'both'):
                    baseline = 'prior' if k == 'clock' else 'adapt'
                    old = films[baseline][6*g+j]
                    assert old['seed'] == r['seed']
                    u = np.array(film['tape'])[:, 1:4]
                    diff = np.any(u != np.asarray(old['pitch'][1]), axis=1)
                    item[k].update(film_agreement=not diff.any(),
                          changed_frames=int(sum(diff)),
                          old=[t[1] for t in old['times']])
            yield item
        print(roster.ROOT, g, score.past.job.base.cpu(), flush=True)


def main():
    old = replay.ROOT/'results.json.gz'
    forecasts = pilot.train.ROOT/'results.json.gz'
    files = [ROOT/'PROTOCOL.md', Path(__file__), old, forecasts, replay.JS, sim.CPP, sim.FIT,
             fork.CONTACT, sim.base.SCRIPT, setup.base.JS, *(Path(m.__file__) for m in (
             setup, pilot, fresh, replay, timing, sim, fork, timing.ref, timing.ref.body,
             sim.base, repeat_cause, score, score.audit, score.stop))]
    cache = json.loads(gzip.decompress(old.read_bytes()))['rows']
    films = json.loads(gzip.decompress(forecasts.read_bytes()))['data']
    code = fork.source()
    assert code.count('if(r>.076) return count;') == 1
    with (fork.runtime() as solve, patch.object(fork, 'source', return_value=code.replace(
            'if(r>.076) return count;', 'if(r>.076 && count==0) return count;')),
          fork.runtime() as plane):
        parts = {str(i): list(block(r, files, cache, films, solve, plane))
                 for i, r in ((1736, pilot), (1737, fresh))}
    data = dict(rows=parts, cpu=score.past.job.base.cpu(), pins=repeat_cause.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
