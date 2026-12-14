"""CL014. Upper bounds for feedback, never imported by a live controller."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from .early_recovery import digest

ROOT = Path('artifacts/cl014_reactive_coverage')
OLD = ROOT.parent/'tt2390_late_choice'
NAMES = ('upward', 'next')
OFFSETS = (0., -.001, .001)


def captured(score, a, sim, cut, latch, tapes, delay):
    original = sim.trajectories
    history = np.full((len(tapes), 120, 17), np.nan)
    def trace(*args, **kwargs):
        return original(*args, traces=history, **kwargs)
    with patch.object(sim, 'trajectories', trace):
        result = score(a, sim, cut, latch, tapes)
    before = history[:, delay, :11]
    np.testing.assert_allclose(before, np.repeat(before[:1], len(before), axis=0), atol=1e-10, rtol=0)
    assert np.isfinite(before).all()
    return result['legal'].astype(bool), before[0]


def capture(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2391_late_audit as audit
    t, s = audit.T, audit.T.S
    old, items, _ = audit.load()
    a, motor, sim = s.L.setup(slot)
    cases = s.cases(motor)[14:]
    with np.load(t.C.BANK) as bank:
        learned = bank['z']
    rows = []
    with s.L.P.T.course(a), s.L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot, 20, 4):
            r, cut, latch, ref, q, eta, base, *_ = cases[i]
            assert items[i]['prefix'] == r['prefix']
            u = s.P.T.motion(ref, motor.limits, q, eta, np.vstack([base, learned]))
            for j in range(2):
                delay = items[i]['first'] + 2*j
                ref_y = old[i, 1+j]
                if not ref_y[:, 0].any():
                    continue
                tapes = t.splice(u, delay)
                assert np.all(tapes[:, :delay] == u[0, :delay])
                outcomes, states = [], []
                for dz in OFFSETS:
                    scene = s.A.shifted(a, cut, dz) if dz else cut
                    y, state = captured(s.D.score, a, sim, scene, latch, tapes, delay)
                    outcomes.append(y)
                    states.append(state)
                paid = np.stack(outcomes, axis=1)
                np.testing.assert_array_equal(paid[:, 0], ref_y[:, 0])
                np.testing.assert_array_equal(paid[paid[:, 0]], ref_y[paid[:, 0]])
                rows.append(dict(i=i, j=j, paid=paid, before=states))
                print(i, j, paid.sum(0), round(process_time()-start, 2), flush=True)
    path = ROOT/f'part-{slot}.npz'
    np.savez_compressed(path, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    path.with_suffix('.json').write_text(json.dumps(dict(plan=digest(ROOT/'PROTOCOL.md'),
        data=digest(path), cpu=process_time()-start), indent=2)+'\n')


def split(paid, heights):
    """Find the largest feasible threshold gap between adjacent physical heights."""
    assert paid.shape == (len(paid), 3) and np.all(np.isfinite(heights))
    if paid.all(1).any():
        j = int(np.flatnonzero(paid.all(1))[0])
        return dict(actions=[j, j], threshold=None, gap_mm=None)
    order = np.argsort(heights, kind='stable')
    best = None
    for boundary in (1, 2):
        low, high = order[:boundary], order[boundary:]
        z0, z1 = heights[low[-1]], heights[high[0]]
        a = np.flatnonzero(paid[:, low].all(1))
        b = np.flatnonzero(paid[:, high].all(1))
        if z0 < z1 and len(a) and len(b):
            gap = float(1000*(z1-z0))
            if best is None or gap > best['gap_mm']:
                best = dict(actions=[int(a[0]), int(b[0])], threshold=float((z0+z1)/2), gap_mm=gap)
    return best


def load():
    files = [ROOT/'PROTOCOL.md', Path(__file__), OLD/'protocol.json']
    old = np.zeros((20, 3, 330, 3), bool)
    for slot in range(3):
        f = OLD/f'part-{slot}.npz'
        files.extend((f, f.with_suffix('.json')))
        assert json.loads(f.with_suffix('.json').read_text()) == dict(
            plan=digest(OLD/'protocol.json'), data=digest(f))
        with np.load(f) as data:
            np.testing.assert_array_equal(data['i'], np.arange(slot, 20, 3))
            old[data['i']] = data['y']
    rows = json.loads((OLD/'protocol.json').read_text())['items']
    cases = {}
    cpu = 0.
    for slot in range(4):
        f = ROOT/f'part-{slot}.npz'
        files.extend((f, f.with_suffix('.json')))
        meta = json.loads(f.with_suffix('.json').read_text())
        assert meta['plan'] == digest(ROOT/'PROTOCOL.md') and meta['data'] == digest(f)
        cpu += meta['cpu']
        with np.load(f) as d:
            for i, j, y, state in zip(d['i'], d['j'], d['paid'], d['before'], strict=True):
                assert (i, j) not in cases and i % 4 == slot
                np.testing.assert_array_equal(y[:, 0], old[i, 1+j, :, 0])
                np.testing.assert_array_equal(y[y[:, 0]], old[i, 1+j, y[:, 0]])
                assert y.shape == (330, 3) and state.shape == (3, 11)
                cases[int(i), int(j)] = (y, state[:, 2])
    assert set(cases) == set(zip(*np.where(old[:, 1:, :, 0].any(2))))
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}
    return old, rows, cases, cpu, pins


def summarize(covered, base, rows):
    extra = sorted(set(covered['gap5'])-set(covered['same']))
    saves = [i for i in extra if not base[i]]
    panels = sorted({rows[i]['panel'] for i in extra})
    return dict(counts={k: len(v) for k, v in covered.items()}, ids=covered, extra=extra, saves=saves,
                panels=panels, passed=len(extra) >= 3 and len(saves) >= 2 and len(panels) == 2)


def report():
    old, rows, cases, cpu, pins = load()
    scores = {}
    details = []
    for j, phase in enumerate(NAMES):
        covered = {k: [] for k in ('nominal', 'same', 'any', 'gap2', 'gap5', 'gap10')}
        for i, r in enumerate(rows):
            if (i, j) not in cases:
                continue
            won, heights = cases[i, j]
            rule = split(won, heights)
            fixed = bool(won.all(1).any())
            covered['nominal'].append(i)
            if fixed:
                covered['same'].append(i)
            if won.any(0).all():
                covered['any'].append(i)
            for gap in (2, 5, 10):
                if fixed or (rule is not None and rule['gap_mm'] >= gap):
                    covered[f'gap{gap}'].append(i)
            details.append(dict(i=i, launch=r['launch'], leg=r['leg'], phase=phase,
                                delay=r['first']+2*j, z=heights.tolist(),
                                wins=won.sum(0).tolist(), rule=rule,
                                max_heights_one_finish=int(won.sum(1).max()),
                                min_gap_mm=float(1000*np.diff(np.sort(heights)).min())))
        scores[phase] = summarize(covered, old[:, 0, 0, 0], rows)
    union = {k: sorted(set(scores['upward']['ids'][k]+scores['next']['ids'][k])) for k in covered}
    return dict(advance=any(m['passed'] for m in scores.values()), by_time=scores, union=union,
                cpu=cpu, simulations=len(cases)*330*3, pins=pins, details=details)


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        data = report()
        (ROOT/'results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        print(data['advance'], data['cpu'], data['simulations'])
        for k, entry in data['by_time'].items():
            print(k, entry['counts'], entry['extra'], entry['saves'])
    else:
        capture(int(sys.argv[1]))
