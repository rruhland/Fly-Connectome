"""Fault warnings from the recent ball track and relative blade motion."""
from pathlib import Path
import sys

import numpy as np

from . import tt1546_early_alert as A, tt1065_rotary_transfer as R
from .tt4_transfer_trial import _read, _write, _hash


ROOT = Path('artifacts/tt1730_approach_history')
PLAN = ROOT / 'protocol.json'
LATER = {'1605': 'tt1605_new_learning', '1652': 'tt1652_live_strokes'}


def historical():
    for r in _read(A.D.ROOT / 'summary.json')['rows']:
        yield 'mixed', A.D.read(Path(r['f']))['points'][r['point']], r['leg']
    for n in (1451, 1502, 1507, 1543):
        folder = ROOT.parent / A.B.SOURCES[n]
        yield from series(str(n), folder, 'prior')


def series(name, folder, stem):
    for i, digest in enumerate(_read(folder / f'{stem}.json')['files']):
        path = folder / f'{stem}-{i:02}.json.gz'
        assert _hash(path) == digest
        for pt in _read(path)['points']:
            for k in range(1, len(pt['windows'])):
                yield name, pt, k


def later():
    for name, path in LATER.items():
        yield from series(name, ROOT.parent / path / 'prior', 'fixed')


def flight(x, corrected=True):
    """Camera-only approximation at y = -1.53 m, with one possible bounce."""
    x, y, z, vx, vy, vz = x
    dt = (-1.53 - y) / min(-.5, vy)
    tb = (vz + np.sqrt(max(0., vz*vz + 19.62*(z-.78)))) / 9.81
    # An optical sample can continue to descend just below the tabletop.
    if vz < 0 and tb < dt and (corrected or tb > 0):
        tb = max(0., tb)
        rest = (dt-tb)/.88
        z, vz = .78, .87*(9.81*tb-vz)
        dt = tb + rest
    else:
        rest = dt
    return np.array([x+vx*(-1.53-y)/min(-.5, vy), z+vz*rest-4.905*rest**2,
                     dt, vx, vy, vz-9.81*rest])


def features(ticks, arm, end=6, corrected=True):
    ticks = ticks[:end+1]
    sign = A.A.side(ticks[0]['x'])
    x = np.array([flight(t['x'], corrected) for t in ticks])
    x[:, [0, 3]] *= -sign
    x[:, 2] += np.arange(len(x))/60.
    q, ref = [np.array([t[k][:5] for t in ticks]) for k in ('q', 'ref')]
    b, g = arm.pose(np.vstack([q, ref])).reshape(2, len(q), 6)
    b[:, [0, 3]] *= -sign
    g[:, [0, 3]] *= -sign
    scale = np.array([.08, .07, .045, .9, .75, .8])
    delta = (x[-1]-x[:3].mean(0)) / scale
    track = x[-1]/scale
    relative = np.c_[x[:, 0]-b[:, 0], x[:, 1]-b[:, 2], b[:, 1], b[:, 3], b[:, 5]]
    pose_scale = [.07, .07, .08, .25, .25]
    motion = (relative[-1]-relative[:3].mean(0))/pose_scale
    lag = ((g[-1]-b[-1])[[0, 2, 1, 3, 5]])/pose_scale
    return dict(history=np.r_[track, delta, lag], snapshot=np.r_[track, lag],
                camera=np.r_[track, delta], moving=np.r_[track, delta, lag, motion])


def collect(source):
    center, arm = _read(A.PLAN)['center'], R.Arm()
    out = {}
    for name, pt, k in source:
        ticks = pt['windows'][k]['ticks'][:7]
        row = A.case(pt, k, center)
        row.update(features(ticks, arm))
        row['four'] = features(ticks, arm, 4)['history']
        row['uncorrected'] = features(ticks, arm, corrected=False)['history']
        row['low'] = int(any(flight(t['x'], False)[1] < .68 for t in ticks))
        out.setdefault(name, []).append(row)
    return out


ROLES = ('early', 'history', 'snapshot', 'camera', 'moving', 'uncorrected',
         'four', 'same_width', 'online_early', 'online_history', 'shuffled', 'late')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    paths = [Path(__file__), Path(A.__file__), A.PLAN, Path(R.__file__), R.MODEL]
    for path in LATER.values():
        folder = ROOT.parent / path / 'prior'
        paths += [folder/'fixed.json', *sorted(folder.glob('fixed-??.json.gz'))]
    pins = _read(A.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in paths})
    _write(PLAN, dict(pins=pins, roles=ROLES, method=
        'Development on TT1546 through TT1543. Compare frozen TT1546 at +6 with '
        'a width-two Gaussian ridge predictor of failure using the same rewards. '
        'Use the drift in optical projection from the first three controls to +6, '
        'including a bounce for below-table downward tracks, plus blade tracking lag. '
        'Freeze on all earlier panels, excluding all common launch IDs and measured '
        'release fingerprints with either TT1605 or TT1652 prior. Test both later '
        'panels. Secondary online comparisons update only on completed panel shots. '
        'Ablate drift, blade lag and bounce correction. Also try +4, blade motion '
        'and original kernel width. Late (+10) comparator only. Historical diagnostic.',
        gate='Primary frozen history vs frozen early pooled AUC gain >= .03, lower '
             'clipped Brier score and no additional false warnings at > .5. '
             'Report each panel and launch-cluster uncertainty. No action changes.'))


def disjoint(train, held):
    launches = {r['launch'] for r in held}
    releases = {r['release'] for r in held}
    return [r for r in train if r['launch'] not in launches and r['release'] not in releases]


def forecast(train, test, key, width, online=False, shuffled=False):
    """Batch the fixed comparisons, updating online only from completed outcomes."""
    from scipy.spatial.distance import cdist

    x = np.array([r[key] for r in train + test])
    kernel = np.exp(-cdist(x, x, 'sqeuclidean')/(2*width**2))
    n = len(train)
    y = np.array([r['fault'] for r in train], float) - .5
    if shuffled:
        y = np.random.default_rng(17301212).permutation(y)
    if not online:
        return .5 + kernel[n:, :n] @ np.linalg.solve(kernel[:n, :n] + .35*np.eye(n), y)
    scores = []
    for i, r in enumerate(test, start=n):
        scores.append(.5 + kernel[i, :i] @ np.linalg.solve(kernel[:i, :i] + .35*np.eye(i), y))
        y = np.append(y, r['fault']-.5)
    return scores


def evaluate(train, test):
    values = [forecast(train, test, k, 4. if k == 'early' else 2.) for k in ROLES[:7]]
    values += [forecast(train, test, 'history', 4.), forecast(train, test, 'early', 4., online=True),
               forecast(train, test, 'history', 2., online=True),
               forecast(train, test, 'history', 2., shuffled=True), [r['late'] for r in test]]
    rows = [dict(launch=r['launch'], release=r['release'], low=r['low'],
                 fault=r['fault'], scores=s.tolist()) for r, s in zip(test, np.array(values).T)]
    return dict(rows=rows, stats=stats(rows))


def stats(rows):
    y = np.array([r['fault'] for r in rows])
    p = np.clip(np.array([r['scores'] for r in rows]), 0., 1.)
    return dict(A.stats(rows), brier=np.mean((p-y[:, None])**2, axis=0).round(5).tolist(),
                n=len(rows), low=sum(r['low'] for r in rows))


def uncertainty(rows):
    # Paired resampling of whole launches for the frozen AUC difference.
    ids, index = np.unique([r['launch'] for r in rows], return_inverse=True)
    rng = np.random.default_rng(17301212)
    count = rng.multinomial(len(ids), np.full(len(ids), 1./len(ids)), 4000)[:, index]
    y = np.array([r['fault'] for r in rows], bool)
    x = np.array([r['scores'][:2] for r in rows])
    diff = x[y, None] - x[None, ~y]
    gain = np.diff((diff > 0) + .5*(diff == 0), axis=-1)[:, :, 0]
    num = ((count[:, y] @ gain)*count[:, ~y]).sum(1)
    den = count[:, y].sum(1)*count[:, ~y].sum(1)
    return np.quantile(num[den > 0]/den[den > 0], [.025, .975]).round(4).tolist()


def passed(s):
    return (s['auc'][1] >= s['auc'][0]+.03 and s['brier'][1] < s['brier'][0]
            and s['false'][1] <= s['false'][0])


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    dev, held = collect(historical()), collect(later())
    before = sum(dev.values(), [])
    train = disjoint(before, sum(held.values(), []))
    results = {k: evaluate(train, test) for k, test in held.items()}
    rows = sum([r['rows'] for r in results.values()], [])
    s = stats(rows)
    summary = dict(protocol=_hash(PLAN), roles=ROLES, development=len(before),
                   train=len(train), launches=sorted({r['launch'] for r in train}),
                   releases=sorted({r['release'] for r in train}), results=results,
                   pooled=s, auc_gain_interval=uncertainty(rows), passed=passed(s))
    _write(ROOT/'summary.json', summary)
    print(ROLES, s, summary['auc_gain_interval'], passed(s))
    for name, data in results.items():
        print(name, data['stats'])


if __name__ == '__main__':
    for action in sys.argv[1:]:
        {'design': design, 'run': run}[action]()
