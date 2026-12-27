"""CL1666. Independent replay and withheld stress on frozen pitch choices."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import shared_departure as trial, paired_lift
from .shared_departure import ROOT, ALL, TAGS, past, fork, pins, cpu_time

SEARCH = ROOT/'search.json.gz'
WORLDS = ('native', 'shift', 'minus', 'plus', 'shiftMinus', 'shiftPlus', 'delay', 'shiftDelay')
GROUPS = dict(native=[0], both=[0, 1], recoil=list(range(6)), delayed=[0, 1, 6, 7], full=list(range(8)))
DELAY = [6, 7]
ARMS = [(0., 0.), (.2, 0.), (0., -3), (0., 3), (.2, -3), (.2, 3)]


def delay(r, tape):
    """Delay rates by one read. Reapply caps at the recipient time."""
    v = np.diff(tape[:, :, 1:4], axis=1, prepend=tape[:, :1, 1:4])
    late = np.zeros_like(v)
    late[:, 1:] = v[:, :-1]
    out = past.project(r, r['start'], late)
    assert np.all(out[:, r['start'], 1:4] == tape[:, r['start']-1, 1:4])
    return out


def bands(r):
    v = r['params'][-4]
    grid = dict(nominal=[v], sign=[-abs(v), abs(v)], both=[-abs(v), 0., abs(v)],
                near=trial.spins(r, 'near'), gentle=trial.spins(r, 'gentle'),
                nearGrid=[v+k for k in range(-3, 4)], gentleGrid=list(range(-5, 6)),
                zero=list(range(-30, 31)), local=[v+k for k in range(-10, 11)])
    grid['bothGrid'] = sorted(set(grid['both']+[k for k in grid['zero'] if abs(k) <= abs(v)]))
    x = sorted({s for vals in grid.values() for s in vals})
    return x, {k: [x.index(t) for t in a] for k, a in grid.items()}


def radius(scores, ids):
    """Minimum score at all centered offsets through each integer radius."""
    half = len(ids)//2
    assert 2*half+1 == len(ids)
    center = scores[ids]
    runs = np.minimum.accumulate(np.minimum(center[half:], center[half::-1]), axis=0)
    return np.stack([(runs >= t).sum(0)-1 for t in (1, 2)], axis=-1)


def match(native, instrument):
    clean = np.where(instrument[..., 3:4] < 0, 0., instrument)
    np.testing.assert_array_equal(native, clean)


def continuation(read, r, chosen, p):
    result = {}
    for name, a in chosen['branches'].items():
        u = np.stack([trial.unpack(r, positions) for positions in a['pitch']])
        base = trial.unpack(r, chosen['pitch']['both'])
        cut = a['cut']
        for tape in u:
            past.check(r, r['start'], tape)
            assert np.array_equal(tape[:cut], base[:cut])
        h = np.stack([read(params, u)[:, :3] for params in p])
        split = h[np.arange(6), 1+np.arange(6)//2]
        output = {}
        for label, values in [('common', h[:, 0]), ('split', split)]:
            assert trial.summary(values, r['deadline']) == a[label]
            stats = trial.contacts(values, r['deadline'])
            output[label] = np.stack(stats, axis=1).tolist()
        result[name] = output
    return result


def quality(r, u):
    p = np.array(r['params'])
    result = paired_lift.motion(p, u, r['start'], r['stop'])
    v = paired_lift.archive.measured(p, u)
    stop = r['stop']
    q = v[stop:stop+16]-v[stop]
    result['peak'] = float(np.linalg.norm(q, axis=1).max())
    return result


def evaluate(read, verify, r, chosen):
    end = r['deadline']
    u = np.stack([trial.unpack(r, chosen['pitch'][name]) for name in ALL])
    assert np.array_equal(u[0], r['tape']) and np.array_equal(u[1], trial.exact(r))
    late = delay(r, u)
    for tape in np.vstack([u, late]):
        past.check(r, r['start'], tape)
    grid, ids = bands(r)
    h = np.zeros((len(WORLDS), len(grid), len(u), 3, 5))
    for j, values in enumerate(ARMS):
        p = trial.plant(r['params'], *values)
        tapes = np.concatenate((u, late)) if j < 2 else u
        for k, s in enumerate(grid):
            p[-4] = s
            estimate = read(p, tapes)[:, :3]
            h[j, k] = estimate[:len(u)]
            if j < 2:
                h[DELAY[j], k] = estimate[len(u):]
            if k in ids['both']+ids['near']+ids['gentle']:
                match(verify(p, tapes)[:, :3], estimate)
    # Spin alone cannot alter contact time, geometry, or approach speed.
    assert np.all(h[:, :, :, 0, :1] == h[:, :1, :, 0, :1])
    assert np.all(h[:, :, :, 0, 2:] == h[:, :1, :, 0, 2:])
    counts = np.stack(trial.contacts(h, end), axis=-1)
    nominal = verify(r['params'], u)
    all_hits = past.score(nominal, end)[0]
    assert all_hits[:2].tolist() == [r['actual']['n'], r['branches'][-1]['n']]
    for j, tag in enumerate(TAGS):
        check = counts[:2, ids[tag]].min((0, 1))[[0, 1, j+2]]
        assert check.tolist() == chosen['grades'][tag]
    branches = continuation(verify, r, chosen, trial.settings(r, 'both'))
    strengths = {}
    ranges = {}
    for k, worlds in GROUPS.items():
        score = counts[worlds].min(axis=0)
        strengths[k] = {tag: score[ix].min(0).tolist() for tag, ix in ids.items()}
        ranges[k] = {tag: radius(score, ids[tag]).tolist() for tag in ('zero', 'local')}
    # Keep the combined grid checks compact. The nominal hit field is SI.
    tapes = []
    for j, name in enumerate(ALL):
        tag = name if name in TAGS else 'both'
        raw = h[:2, ids[tag+'Grid'], j, 1:3]
        speed, rise, radius_mm, time, _ = np.moveaxis(raw, -1, 0)
        active = (time > 0) & (time < end)
        masks = np.stack([time < 0, time == 0, time >= end, active & (speed <= .05),
                          active & (rise < .045)], axis=-1)
        tapes.append(dict(name=name, motion=quality(r, u[j]), nominal=int(all_hits[j]),
                          edges=raw.max((0, 1)).tolist(), minima=raw.min((0, 1)).tolist(),
                          failures=masks.sum((0, 1)).tolist(), grid=tag+'Grid'))
    digits = counts[..., 0]*3+counts[..., 1]
    assert digits.max() <= 8
    return dict(seed=r['seed'], e=r['e'], v=r['params'][-4], cue=chosen['cue'], t1=chosen['lastFirst'],
                deadline=end, branches=branches, grid=grid, ids=ids, tests=strengths, ranges=ranges, tapes=tapes,
                scores=[[''.join(map(str, v)) for v in a.T] for a in digits],
                native=h[0, ids['nominal'][0]].tolist())


def main():
    frozen = json.loads(gzip.decompress(SEARCH.read_bytes()))
    assert pins(map(Path, frozen['pins'])) == frozen['pins']
    files = [SEARCH, Path(__file__), Path(trial.__file__), Path(paired_lift.__file__),
             Path(paired_lift.archive.__file__), Path(paired_lift.archive.motion.__file__)]
    rows = []
    with fork.runtime() as verify, past.observe() as read:
        for chosen, r in zip(frozen['rows'], trial.read_cases().values(), strict=True):
            assert chosen['seed'] == r['seed']
            x = evaluate(read, verify, r, chosen)
            rows.append(x)
            print(r['seed'], [x['tests']['both'][name+'Grid'][2+i] for i, name in enumerate(TAGS)],
                  round(cpu_time(), 2), flush=True)
    result = dict(rows=rows, motions=ALL, worlds=WORLDS, groups=GROUPS, pins=pins(files), cpu=cpu_time())
    with (ROOT/'audit.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
