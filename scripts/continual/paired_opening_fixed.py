"""CL1674 follow-up. How many arrivals can share one opening?"""
import gzip
import json
from pathlib import Path

import numpy as np

from . import paired_opening_room as room
from .paired_opening_room import ROOT, TICKS, screen, study, run, motor, law, fork, train, ref, src


PANELS = ('switch', 'gentle')
MODES = ('flex', 'practice', 'other', 'practice_early', 'other_early', 'practice_pair', 'other_pair')


def maximum(x):
    return [int(i) for i in np.unravel_index(x.argmax(), x.shape)]


def bounds(n, choices):
    """Arrival × arm × opening × continuation. All selections use hindsight."""
    both = n.sum(1)
    fixed = both.sum(0)
    early = both.max(2).sum(0)
    separate = n.max(3).sum((0, 1))
    a, b = choices.transpose(2, 0, 1)
    i, j = np.indices(a.shape)
    original = n[i, j, a, b].sum()
    late = n[i, j, a].max(2).sum()
    highest = n.max((2, 3)).sum()
    assert original <= late <= highest
    assert fixed.max() <= early.max() <= separate.max() <= highest
    return dict(fixed=fixed.max(), pair=maximum(fixed), early=early, separate=separate,
                arrival=both.max((1, 2)).sum(), informed=highest,
                flex=original, flex_best_late=late)


def hindsight(rows):
    n = np.array([r['grid'] for r in rows])
    choices = np.array([r['choices'] for r in rows])
    return dict(nominal=bounds(n[:, :, 1], choices), floor=bounds(n.min(2), choices))


def plans(fit, opposite):
    """Neither set of fixed choices sees a return from this target panel."""
    return dict(practice=int(fit['backed'].sum(0).argmax()),
                practice_pair=maximum(fit['credit'].sum(0)),
                other=int(opposite['early'].argmax()), other_pair=opposite['pair'])


def decision(fit, plan, e, m, mode):
    t, r = study.cues(e, m[:24].reshape(3, 8)[:, :3].sum(1))
    if t is None or mode == 'flex':
        return screen.choose(fit, t, r, 'flex')
    if mode.endswith('_pair'):
        return tuple(plan[mode])
    a = plan[mode.removesuffix('_early')]
    if mode.endswith('_early') or r is None:
        return a, 0
    return a, int((study.kernel(fit['revision'], r) @ fit['credit'][:, a]).argmax())


def history(play, sim, group, arm, fit, plan, originals):
    bank = run.start(len(MODES))
    rows = []
    for e in group:
        r = e['r']
        p = train.alt.exchange(e['p'][0]) if arm else e['p'][0]
        pairs = [decision(fit, plan, e, m, role) for m, role in zip(bank, MODES, strict=True)]
        a, b = np.asarray(pairs).T
        x = study.rates(e, fit['early'][a], fit['late'][b])
        u, _ = play(p, e, x, bank)
        motor.check_commands(e, u)
        timed = np.stack([run.fit.prev.count(sim(room.drop_timing.desynchronize(p, t), u, e['setup']),
                                             e['deadline']) for t in TICKS])
        start = r['start']
        if start is not None:
            original = originals[r['seed']]
            np.testing.assert_array_equal(timed[:, 0], original['flex'][arm])
            np.testing.assert_array_equal(pairs[0], original['choices'][arm])
        else:
            assert not timed.any()
        rows.append(dict(panel=e['panel'], group=r['group'], offer=r['offer'], seed=r['seed'],
                         active=start is not None, arm=arm, pairs=pairs, timed=timed,
                         initial=(u != u[0]).any((1, 2))))
    return rows


def summary(rows):
    timed = np.array([r['timed'] for r in rows])
    n = timed[:, 1]
    delta = n-n[:, :1]
    first = np.array([r['offer'] == 0 for r in rows])
    return dict(hits=n.sum(0), first=n[first].sum(0), floor=timed.min(1).sum(0),
        pairs=(n >= 2).sum(0), triples=(n >= 3).sum(0), won=delta.clip(min=0).sum(0),
        lost=(-delta).clip(min=0).sum(0), changed=np.sum([r['initial'] for r in rows], axis=0))


def main():
    files = [*room.inputs(), Path(__file__), ROOT/'FIXED.md', ROOT/'room.json.gz']
    record = json.loads(gzip.decompress(files[-1].read_bytes()))
    assert src.pins(list(map(Path, record['pins']))) == record['pins']
    originals = {r['seed']: r for r in record['rows']}
    grid = {panel: hindsight([r for r in record['rows'] if panel == r['panel'] or panel == 'both'])
            for panel in (*PANELS, 'both')}
    fit = screen.model(files)
    fixed = {panel: plans(fit, grid[other]['floor']) for panel, other in zip(PANELS, PANELS[::-1])}
    print('plans', fixed, flush=True)
    rows = []
    with run.runtime() as play, law.runtime(fork) as sim:
        for group in room.histories(files):
            for arm in (0, 1):
                plan = fixed[group[0]['panel']]
                rows.extend(history(play, sim, group, arm, fit, plan, originals))
    stats = {}
    for panel in PANELS:
        for arm in (0, 1):
            key = f'{panel}-{arm}'
            stats[key] = s = summary([r for r in rows if r['panel'] == panel and r['arm'] == arm])
            print(key, s)
    room.save(ROOT/'fixed.json.gz', dict(grid=grid, plans=fixed, stats=stats, rows=rows,
              modes=MODES, pins=src.pins(files), cpu=ref.job.cpu()))


if __name__ == '__main__':
    main()
