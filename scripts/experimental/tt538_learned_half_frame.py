"""Learn one missing odd-clock optical transition from actually exposed stereo."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt536_interleaved_vision as V
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt538_learned_half_frame')
PLAN = ROOT / 'protocol.json'
MODEL = ROOT / 'transition.json'
GRADE = ROOT / 'held-optics.json'
DT = 1 / 60.
VELOCITY_GATE = 1.10
VERSION = 'tt538-single-half-frame-reversal'


def seal():
    p = V.seal()
    decks = {role: [dict(**row, ordinal=i) for i, row in enumerate(p['optical_audit']) if i % 2 == offset]
             for role, offset in [('train', 0), ('held', 1)]}
    decks['play'] = [dict(**row, ordinal=i) for i, row in enumerate(p['live_pilot'])]
    ids = [row['id'] for rows in decks.values() for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('A source release straddles fit, held optics or live play')
    pins = [_read(V.PLAN)['pins'], {str(f): _hash(f) for f in (Path(__file__), V.PLAN,
             *(V.filename('audit', 'dense', s['ordinal']) for k in ('train', 'held') for s in decks[k]))}]
    d = dict(schema=VERSION, decks=decks, pins=pins[0] | pins[1],
             rule='Use actual independent fresh odd stereo as the label. A public-only two-arc intersection '
                  'estimates rebound surface and velocity change during training. Fit robust equal-release '
                  'medians. Extrapolate that same empirical local transition only in the missing 1/60 s interval. '
                  'Keep all observed even packets byte-identical and never create state during missing stock support.',
             gate='Require fit support >=4 optical reversals on >=3 distinct releases. On frozen held native '
                  'trajectories require >=4 actual postbounce odd rows on >=3 releases, >=25% lower mean position '
                  'and velocity errors immediately after bounce, >0 mean improvements on all actual approach odds, '
                  'and <=0.5 mm / <=0.07 m/s mean degradation on other approach odds. Report negatives and per-release.',
             play='If optics gate clears, play all eight disjoint TT536 starts with unchanged TT503 and opponent, '
                  'reuse the archived exact stock role, no additional odd camera renders. Report all actual returns, '
                  'no-feeds, losses and same-receipt changes. No tune on held optics or on scores.')
    if PLAN.exists():
        if _read(PLAN) != d:
            raise ValueError('Pinned TT538 sources changed')
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        _write(PLAN, d)
    return d


def fresh(row, odd=False):
    key = 'odd_sample_age' if odd else 'stock_sample_age'
    if row[key] is None or abs(row[key]) > 1.e-9:
        return None
    y = row['used'] if odd else row['base']
    if y is None or (odd and not row['odd_used']):
        return None
    return np.asarray(y)


def public_tapes(p, role):
    return [_read(V.filename('audit', 'dense', r['ordinal'])) for r in p['decks'][role]]


def transition_samples(rows):
    """Purely visible reversal and independent fresh stereo readout, never native times/heights."""
    last = -10
    for i in range(1, len(rows), 2):
        if i - last <= 4:
            continue
        y = fresh(rows[i], odd=True)
        if y is None or y[4] >= -VELOCITY_GATE or y[5] < .9:
            continue
        # Permit the last falling even state to be three clocks back for fitting
        # when the actual reversal was captured on an intervening even exposure.
        for span in (1, 3):
            j = i - span
            if j < 0:
                continue
            x = fresh(rows[j])
            extrap = rows[j + 1]['base']
            if x is None or extrap is None or x[4] >= -VELOCITY_GATE or x[5] > -.9:
                continue
            extrap = np.asarray(extrap)
            if abs(rows[j + 1]['stock_sample_age'] - DT) > 1.e-9:
                continue
            a = (extrap[3:] - x[3:]) / DT
            tau = span * DT
            if np.linalg.norm(y[:2] - x[:2] - x[3:5] * tau) > .050:
                continue
            # Intersection of the falling and rising short visible trajectories.
            # The 1-tick stock forecast supplies acceleration, not contact truth.
            z = x[2] - y[2] + y[5] * tau - .5 * a[2] * tau**2
            slope = x[5] - y[5] + a[2] * tau
            t = -z / slope
            if not 0. <= t <= tau:
                continue
            pre = x[3:] + a * t
            post = y[3:] - a * (tau - t)
            hit = x[:3] + x[3:] * t + .5 * a * t*t
            if post[2] < .8:
                continue
            yield dict(tick=i, window=span, point=hit, incoming=pre, outgoing=post)
            last = i
            break


def fit(p):
    full = {a['id']: list(transition_samples(a['optical_rows']))
            for a in public_tapes(p, 'train')}
    heights = [r['point'][2] for records in full.values() for r in records]
    if not heights:
        return dict(trained=False, counts={str(k): len(v) for k, v in full.items()})
    # Learn the dominant repeatedly observed reversal surface. A cluster width is
    # an optical tolerance, not a preset table position or native bounce label.
    radius = .025
    mode = max(heights, key=lambda h: sum(abs(h-v) < radius for v in heights))
    kept = {i: [r for r in s if abs(r['point'][2] - mode) < radius] for i, s in full.items()}
    U = [r for s in kept.values() for r in s]
    per = [s for s in kept.values() if s]
    if len(U) < 4 or len(per) < 3:
        return dict(trained=False, candidates={str(k):len(v) for k,v in full.items()},
                    admissible={str(k):len(v) for k,v in kept.items()})

    def robust(f):
        return float(np.median([np.median([f(z) for z in s]) for s in per]))
    h = robust(lambda z: z['point'][2])
    scatter = max(.001, robust(lambda z: abs(z['point'][2] - h)))
    # Support the training impact envelope plus a typical half-step's travel in
    # each axis, learned from public inbound vectors (minimum pad is optical noise).
    center = np.asarray([z['point'][:2] for z in U])
    pad = np.maximum(.015, np.median([abs(z['incoming'][:2]) for z in U], axis=0) * DT)
    d = dict(trained=True, height=h, height_scatter=scatter, restitution=robust(
             lambda z: -z['outgoing'][2] / z['incoming'][2]),
             depth_retention=robust(lambda z: z['outgoing'][1] / z['incoming'][1]),
             lateral_shift=robust(lambda z: z['outgoing'][0] - z['incoming'][0]),
             low=(center.min(axis=0)-pad).tolist(), high=(center.max(axis=0)+pad).tolist(),
             admissible={str(k):len(v) for k,v in kept.items()},
             candidates={str(k):len(v) for k,v in full.items()},
             labels={str(k): v for k,v in kept.items()})
    return V.C.servo.util.normalize(d)


class Transition:
    """Optional readout. Its inferred states never feed back into stock optics."""
    def __init__(self, model):
        self.m = model
        self.low = np.asarray(model['low']); self.high = np.asarray(model['high'])
        self.previous = None
        self.ticks = Counter()

    def step(self, t, x, age):
        if t % 2 == 0:
            self.previous = (x if age is not None and abs(age) < 1.e-9 else None)
            return x
        p = self.previous
        if (p is None or x is None or age is None or abs(age-DT)>1.e-9
                or p[4] >= -VELOCITY_GATE or p[5] > -.9):
            return x
        h, s = self.m['height'], self.m['height_scatter']
        if x[2] > h - s or p[2] < h:
            return x
        self.ticks['below_learned_surface'] += 1
        a = (x[3:] - p[3:])/DT
        # Solve the quadratic through the learned optical surface in the next
        # half-frame, preserving the original public free-flight trajectory.
        disc = p[5] * p[5] - 2. * a[2] * (p[2]-h)
        if disc <= 0.:
            return x
        hit = 2. * (p[2]-h) / (-p[5] + np.sqrt(disc))
        if not (0. <= hit < DT):
            return x
        center = p[:3] + p[3:]*hit + .5*a*hit*hit
        if np.any(center[:2] < self.low) or np.any(center[:2] > self.high):
            self.ticks['outside_visible_support'] += 1
            return x
        before = p[3:] + a*hit
        after = before * [1., self.m['depth_retention'], -self.m['restitution']]
        after[0] += self.m['lateral_shift']
        end = DT-hit
        self.ticks['used'] += 1
        return np.r_[center+after*end+.5*a*end*end, after+a*end]


def metrics(items):
    def one(key):
        E = np.asarray([r[key]-r['truth'] for r in items])
        if not len(E):
            return None
        p, v = np.linalg.norm(E[:,:3], axis=1)*1000., np.linalg.norm(E[:,3:], axis=1)
        return dict(position_mm=float(np.mean(p)), velocity_mps=float(np.mean(v)),
                    position_p90_mm=float(np.quantile(p,.9)), velocity_p90_mps=float(np.quantile(v,.9)))
    return dict(n=len(items), releases=len({r['id'] for r in items}),
                changed=sum(r['changed'] for r in items),
                by_mode={k:one(k) for k in ('base','learned','actual_odd')})


def held(p, model):
    Q, per = [], []
    for g in public_tapes(p, 'held'):
        m = Transition(model); R = []
        for z in g['optical_rows']:
            x = None if z['base'] is None else np.asarray(z['base'])
            y = m.step(z['t'], x, z['stock_sample_age'])
            if not z['t'] % 2 and y is not x:
                raise ValueError('Even optical packet modified')
            # Native evaluator starts here, after the optical readout. No gate
            # inside the Transition knows this phase, coordinate or velocity.
            n = np.asarray(z['native_evaluation_only'])
            if not z['t'] % 2 or x is None or not (-1.64<n[1]<-.50 and n[4]<-1.1 and n[2]>.74):
                continue
            R.append(dict(id=g['id'],t=z['t'],truth=n,base=x,learned=y,
                          actual_odd=np.asarray(z['used']),changed=y is not x,
                          rebound=z['native_post_bounce_20ms']))
        Q.extend(R)
        per.append(dict(id=g['id'],use=dict(m.ticks),all=metrics(R),
                        bounce=metrics([r for r in R if r['rebound']])))
    groups = dict(all=metrics(Q),bounce=metrics([r for r in Q if r['rebound']]),
                  normal=metrics([r for r in Q if not r['rebound']]))
    B,N,A = (groups[k]['by_mode'] for k in ('bounce','normal','all'))
    advance = groups['bounce']['n'] >= 4 and groups['bounce']['releases'] >= 3
    for metric in ('position_mm', 'velocity_mps'):
        advance = advance and B['learned'][metric] <= .75 * B['base'][metric] and A['learned'][metric] < A['base'][metric]
    advance = bool(advance and N['learned']['position_mm'] <= N['base']['position_mm'] + .5
                   and N['learned']['velocity_mps'] <= N['base']['velocity_mps'] + .07)
    changed = [r for r in Q if r['changed']]
    return V.C.servo.util.normalize(dict(groups=groups,per_release=per,advance=advance,
                        altered_odd=[r for r in changed], protocol_sha256=_hash(PLAN), model_sha256=_hash(MODEL)))


def fit_and_audit():
    p = seal()
    model = fit(p)
    if MODEL.exists() and _read(MODEL) != model:
        raise ValueError('Changed archived training readout')
    _write(MODEL, model)
    report = held(p, model) if model['trained'] else dict(advance=False, reason='visible support gate did not pass')
    _write(GRADE, report)
    print(model.get('admissible'), model.get('height'), report.get('groups', report), flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('fit','live'))
    args = p.parse_args()
    if args.stage == 'fit':
        fit_and_audit()
