"""Does previous stroke or recovery improve prediction of failure on new releases?"""
from math import atan2, degrees
from pathlib import Path

import numpy as np

from . import tt1781_depth_cue as depth
from .tt4_transfer_trial import _read, _hash, _write


ROOT = Path('artifacts/tt1860_exchange_effect')
SCALES = [.24, .25, .90, 15., 1.]  # TT1544
SPLIT = 1543


def physical(point, delivery):
    """Post-bounce information available only to the auditor."""
    b = delivery['near_bounce']
    s = next(e for e in point['events'] if e['time'] >= b['time']
             and e.get('collider') == 'table' and e['kind'] == 'separation')
    assert s['time']-b['time'] <= .05
    vx, vy, vz = s['velocity']
    x, y, _ = b['ball']
    return [x, -y, -vy, degrees(atan2(vx, -vy)), vz], s['spin']


def public(previous, current):
    """Use optical history, encoders and commands only through swing onset."""
    tick = current['ticks'][0]
    x, y, z, vx, vy, vz = tick['x']
    span = (-1.53-y)/vy
    reach = x+vx*span
    d = depth.cue(tick['x'])
    optical = [x, y, z, vx, vy, vz, span, reach, abs(reach), d[0] if d else -y]
    start, outgoing = previous['outgoing'][0]
    assert start < current['t']
    stroke = [*outgoing, current['t']-start, abs(outgoing[0]-reach)]
    q = np.array(tick['q'][:5])
    lag = tick['ref'][:5]-q
    motion = q-current['pre'][-1]['q'][:5]
    recovery = np.r_[q, lag, motion, abs(lag[0]), abs(lag[3])].tolist()
    return dict(optical=optical, stroke=stroke, recovery=recovery)


def samples():
    p = _read(depth.PLAN)
    assert all(_hash(Path(path)) == h for path, h in p['pins'].items())
    seen = set()
    for panel, i, path in p['sources']:
        game = _read(Path(path))
        assert game['complete']
        for point in game['points']:
            multiple = False
            for row in depth.B.point_rows(point, i, str(panel)):
                k = row['leg']
                d = point['placements']['delivered'][k]
                v, spin = physical(point, d)
                if k:
                    last = multiple
                    multiple = bool(sum(abs(np.subtract(v, old)) >= SCALES) >= 2)
                    assert row['paid'] == bool(d['near_landed'])
                    if row['prefix'] not in seen:
                        seen.add(row['prefix'])
                        a, b = point['windows'][k-1:k+1]
                        x, dep, speed, angle, rise = v
                        span = (1.53-dep)/speed
                        reach = x+np.tan(np.deg2rad(angle))*(1.53-dep)
                        actual = [*v, *spin, span, float(reach), float(abs(reach)), rise*span-4.905*span**2]
                        yield dict(panel=panel, slot=i, launch=row['launch'], leg=k,
                                   prefix=row['prefix'], paid=row['paid'], multiple=multiple,
                                   repeat=multiple and last, actual=actual, **public(a, b))
                old = v


def predict(train, test, groups, penalty=24.):
    """Fixed ridge least squares on training-standardized features."""
    def features(rows):
        return np.array([sum((r[g] for g in groups), []) for r in rows])
    x = features(train)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1.e-6)
    x = (x-center)/scale
    y = np.array([1.-r['paid'] for r in train])
    w = np.linalg.solve(x.T@x + penalty*np.eye(x.shape[1]), x.T@(y-y.mean()))
    return np.clip(y.mean() + (features(test)-center)/scale@w, 0., 1.)


def breakdown(data):
    groups = dict(all=data, first=[r for r in data if r['leg']==1],
                  later=[r for r in data if r['leg']>1],
                  other_later=[r for r in data if r['leg']>1 and not r['repeat']],
                  repeated=[r for r in data if r['repeat']])
    return {k:dict(arrivals=len(rows), legal=sum(r['paid'] for r in rows),
                   launches=len({r['launch'] for r in rows})) for k,rows in groups.items()}


def score(rows):
    """Paired bootstrap by entire launch. Training fit is held fixed."""
    keys = list(rows[0]['risk'])
    risk = np.array([[r['risk'][k] for k in keys] for r in rows])
    y = np.array([1.-r['paid'] for r in rows])
    loss = (y[:,None]-risk)**2
    ids, inv = np.unique([r['launch'] for r in rows], return_inverse=True)
    rng = np.random.default_rng(1860)
    counts = rng.multinomial(len(ids), np.full(len(ids),1./len(ids)), size=10000)[:,inv]
    sampled = counts@loss/counts.sum(axis=1,keepdims=True)
    result = {}
    for j,key in enumerate(keys):
        base = keys.index('optical_actual' if 'actual' in key else 'optical')
        result[key] = dict(brier=float(loss[:,j].mean()), mean_risk=float(risk[:,j].mean()),
                           delta=float((loss[:,j]-loss[:,base]).mean()),
                           interval=np.quantile(sampled[:,j]-sampled[:,base], [.025,.975]).tolist())
    return result


def run():
    rows = list(samples())
    early = [r for r in rows if r['panel'] <= SPLIT]
    later = [r for r in rows if r['panel'] > SPLIT]
    assert {r['launch'] for r in early}.isdisjoint(r['launch'] for r in later)
    assert len(early) == 108 and len(later) == 106
    for baseline in [('optical',), ('optical','actual')]:
        for more in [(), ('stroke',), ('recovery',), ('stroke','recovery')]:
            name = '_'.join(baseline + more)
            preds = predict(early, later, baseline + more)
            for row, value in zip(later, preds, strict=True):
                row.setdefault('risk', {})[name] = float(value)
    ROOT.mkdir(exist_ok=True)
    out = ROOT/'rows.json'
    _write(out, rows)
    assert {r['prefix'] for r in rows} == {
        r['prefix'] for r in _read(depth.ROOT/'summary.json')['reports']['0']['rows']}
    files = [Path(__file__), depth.PLAN, depth.ROOT/'summary.json', out]
    pins = {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}
    scores = {name:score(group) for name,group in dict(
        all=later, first=[r for r in later if r['leg']==1],
        later=[r for r in later if r['leg']>1],
        other_later=[r for r in later if r['leg']>1 and not r['repeat']],
        repeated=[r for r in later if r['repeat']]).items()}
    sensitivity = {}
    for penalty in (6,24,96,384):
        group = [r for r in later if r['repeat']]
        faults = np.array([1.-r['paid'] for r in group])
        sensitivity[penalty] = {'_'.join(groups):float(np.mean(
            (predict(early, group, groups, penalty)-faults)**2))
            for groups in [('optical',), ('optical','stroke','recovery'),
                           ('optical','actual'), ('optical','actual','stroke','recovery')]}
    _write(ROOT/'summary.json', dict(pins=pins, training=breakdown(early),
           test=breakdown(later), test_scores=scores, repeated_sensitivity=sensitivity))


if __name__ == '__main__':
    run()
