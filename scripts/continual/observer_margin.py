"""CL1754. Timing margin on first arrivals and on remount histories."""
from collections import Counter
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import readiness_margin as replay, prior_challenge as shared
from . import table_observer as arrivals, remount_response as grip
from .readiness_margin import fork, sim, timing, score


ROOT = Path('artifacts/cl1754_observer_margin')


def histories(files):
    arm = grip.Driver()
    for g in range(4):
        group = []
        for mode in grip.MODES:
            files.extend([arm.path(g, mode), arm.ROOT/f'cost-{mode}-{g}.json'])
            rows = score.read(arm.path(g, mode))[:-1]
            with (patch.dict(replay.MODES, {mode: arm}),
                  patch.object(replay, 'roster', grip)):
                films = replay.capture(g, mode)
            for r, film in zip(rows, films, strict=True):
                if mode == 'prior':
                    group.append(dict(seed=r['seed'], panel='remount', offer=r['offer'], group=g))
                dest = group[r['offer']]
                assert dest['seed'] == r['seed'] == film['seed']
                dest[mode] = (r, film)
        yield from group

    constants = sim.constants()
    for i in range(16):
        rows = {}
        for mode in arrivals.MODES:
            files.extend([arrivals.path(i, mode), arrivals.ROOT/f'cost-{mode}-{i}.json'])
            rows[mode], = score.read(arrivals.path(i, mode))
        r = rows['table']
        params = shared.mechanical_start(arrivals, replay, constants, i, r)
        dest = dict(seed=r['seed'], panel='first', offer=0, group=i)
        for mode, a in rows.items():
            assert r['seed'] == a['seed']
            for k in ('warm', 'idle', 'prefix'):
                assert a[k] == r[k]
            assert all(t['issued'] == b['issued'] and t['measured'] == b['measured']
                       for t, b in zip(r['trace'][:17], a['trace'][:17], strict=True))
            dest[mode] = (a, shared.film(i, params, a, mode, sim))
        yield dest


def grade(simulate, plane, pair):
    r, film = pair
    tape = np.array(film['tape'])
    positions = np.array([t['measured'] for t in r['trace'][16:]])
    delta = timing.ref.body.measured(np.array(film['params']), tape)[:-1] - positions
    error = float(abs(delta).max())
    assert error < 1.e-8
    result = replay.judge(simulate, plane, film, r)
    return dict(result, measured=error, start=film['start'], film=film)


def summary(rows, mode):
    part = [r[mode] for r in rows]
    reasons = Counter(c for a in part for c in a['failure'])
    first = Counter(c for a in part if not a['hits'][6] for c in a['failure'])
    result = dict(n=len(rows), reasons=dict(reasons), opening=dict(first),
                  unstarted=sum(a['start'] is None for a in part))
    for field in ('hits', 'high'):
        counts = np.array([a[field] for a in part])
        low = counts.min(1)
        prior = np.array([r['prior'][field] for r in rows]).min(1)
        result[field] = dict(nominal=int(counts[:, 6].sum()), low=int(low.sum()),
                             losses=int((prior-low).clip(min=0).sum()),
                             gains=int((low-prior).clip(min=0).sum()),
                             openings=int((low > 0).sum()),
                             pairs=int((low > 1).sum()),
                             lost_openings=int(((low == 0) & (prior > 0)).sum()))
    return result


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), replay.JS, sim.CPP, sim.FIT, fork.CONTACT,
             sim.base.SCRIPT, grip.setup.base.JS, *(Path(m.__file__) for m in (
             replay, shared, shared.primary, grip, arrivals, timing, sim, fork, timing.ref,
             timing.ref.body, sim.base, replay.repeat_cause, score, score.audit, score.stop))]
    rows, stats = [], {}
    code = fork.source()
    test = 'if(r>.076) return count;'
    assert code.count(test) == 1
    with (fork.runtime() as simulate,
          patch.object(fork, 'source', return_value=code.replace(test, 'if(r>.076 && count==0) return count;')),
          fork.runtime() as plane):
        for item in histories(files):
            for mode in arrivals.MODES if item['panel'] == 'first' else grip.MODES:
                item[mode] = grade(simulate, plane, item[mode])
            rows.append(item)
            print(item['seed'], score.past.job.base.cpu(), flush=True)
    assert len(set(r['seed'] for r in rows)) == 40
    for name, modes in [('remount', grip.MODES), ('first', arrivals.MODES)]:
        sample = [r for r in rows if r['panel'] == name]
        stats[name] = {m: summary(sample, m) for m in modes}
    data = dict(rows=rows, stats=stats, cpu=score.past.job.base.cpu(),
                pins=replay.repeat_cause.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
