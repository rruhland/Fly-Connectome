"""Estimate a table rebound from two wrist-only arcs, with a separate referee."""
from pathlib import Path
from statistics import median
import sys

if __name__ == '__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from scipy.optimize import least_squares

from . import tt1990_wrist_feed as F, tt37_rebound as arcs
from .tt4_arena import BALL_RADIUS
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1991_wrist_rebound')
MIN_SAMPLES = 4
MAX_GAP = 2


def groups(samples):
    segments = []
    for sample in samples:
        if not segments or sample[0] - segments[-1][-1][0] > MAX_GAP:
            segments.append([])
        segments[-1].append(sample)
    return [segment for segment in segments if len(segment) >= MIN_SAMPLES]


def image_residual(samples):
    eyes = np.array([s[1].eye for s in samples])
    rots = np.array([s[1].rotation for s in samples])
    centers = np.array([s[1].center for s in samples])
    focal = np.array([s[1].focal for s in samples])
    pixel = np.array([s[2][:3] for s in samples])

    def residual(positions):
        xyz = np.einsum('nij,nj->ni', rots, positions - eyes)
        z = np.maximum(.035, xyz[:, 2])
        offset = xyz[:, :2] / z[:, None]
        beta = BALL_RADIUS**2 / (z**2 - BALL_RADIUS**2)
        radius = focal * np.sqrt(beta) * (1 + np.sum(offset**2, axis=1) * (1 + beta))**.25
        image = centers + (focal * (1 + beta))[:, None] * offset
        # A partial contour makes the area less dependable than the line of sight.
        return np.c_[(image - pixel[:, :2]), .65 * (radius - pixel[:, 2])].ravel()

    return residual


def arc(p, v, t):
    t = np.asarray(t)[..., None]
    return p + t * v + .5 * t**2 * arcs.accel(v)


def fit_arc(samples, when, method):
    """Fit metric free flight using a known sphere and synchronized camera poses."""
    t = (np.array([s[0] for s in samples]) - when) / 60
    measured = np.array([s[3] for s in samples])
    anchor, rate, accel = arcs.fit(t, measured)
    if method == 'size':
        return anchor, rate, accel, None
    if method != 'projection':
        raise ValueError(method)
    residual = image_residual(samples)

    def error(params):
        p, v = params.reshape(2, 3)
        return residual(arc(p, v, t))

    fit = least_squares(error, np.r_[anchor, rate], loss='soft_l1', f_scale=.75)
    anchor, rate = fit.x.reshape(2, 3)
    return anchor, rate, arcs.accel(rate), float(np.sqrt(np.mean(fit.fun**2)))


def shared_contact(before, after, rise_start, seed, in_p, vin, vout):
    """Constrain the arc intersection to the surveyed face depth."""
    p_t, q_t = (np.array([s[0] for s in group]) for group in (before, after))
    e_p, e_q = image_residual(before), image_residual(after)
    lo, hi = p_t[-1] + .01, q_t[0] - .01
    seed = np.clip(seed, lo, hi)

    def unpack(params):
        tick, x, z, *speeds = params
        return tick, np.array([x, F.TABLE_DEPTH, z]), *np.reshape(speeds, (2, 3))

    def error(params):
        tick, center, v, w = unpack(params)
        start_z = arc(center, v, (rise_start - tick) / 60)[2]
        return np.r_[e_p(arc(center, v, (p_t - tick) / 60)),
                     e_q(arc(center, w, (q_t - tick) / 60)),
                     (start_z - .78) / .035]

    bounds = ([lo, -.3, .80, -2, -4, -3, -2, .3, -4],
              [hi, .3, 1.65, 2, -.3, 4, 2, 4, 4])
    initial = np.clip(np.r_[seed, in_p[[0, 2]], vin, vout], *bounds)
    fit = least_squares(error, initial, bounds=bounds, loss='soft_l1', f_scale=.75)
    tick, p, vin, vout = unpack(fit.x)
    fit_p = e_p(arc(p, vin, (p_t - tick) / 60))
    fit_q = e_q(arc(p, vout, (q_t - tick) / 60))
    return tick, p, vin, vout, *[float(np.sqrt(np.mean(err**2))) for err in (fit_p, fit_q)]


def estimate(public, camera, method):
    cue = public['cue']
    if cue is None:
        return None
    samples = []
    for i, row in enumerate(public['history']):
        camera_at = camera.at(row['q'])
        p = F.point(camera_at, row['pixels'])
        if F.plausible(p):
            samples.append((i, camera_at, row['pixels'], p))
    early = [s for s in samples if s[0] <= cue + 8]
    if not early:
        return None
    rise_start = min(early, key=lambda s: s[3][2])[0]
    # A table reversal is the lowest wrist range reading in the early
    # window. Use the first continuous rising flight after that point.
    incoming = groups(s for s in samples if rise_start < s[0] <= cue + 10)
    if not incoming:
        return None
    before = incoming[0]
    origin = before[-1][0]
    independent = 'projection' if method == 'shared' else method
    p, v, a, pre_rms = fit_arc(before, origin, independent)
    if v[1] >= -.5:
        return None
    dt = (F.TABLE_DEPTH - p[1]) / v[1]
    for _ in range(4):
        dt = (F.TABLE_DEPTH - p[1] - .5 * a[1] * dt**2) / v[1]
    strike = origin + 60 * dt
    approach = -(v[1] + a[1] * dt)
    if not (0 < dt < .30 and approach > .5):
        return None
    candidates = groups(s for s in samples if s[0] > max(strike + 1, public['reopen']))
    # Choose the longest contiguous departure track. A glimpse during the
    # opening roll may be followed by a longer host occlusion.
    if not candidates:
        return None
    after = max(candidates, key=lambda s: (len(s), s[-1][0]))
    incoming_p = arc(p, v, dt)
    incoming_v = v + a * dt
    p, v, a, post_rms = fit_arc(after, strike, independent)
    if method == 'shared':
        strike, p, incoming_v, v, pre_rms, post_rms = shared_contact(
            before, after, rise_start, strike, incoming_p, incoming_v, v)
        approach, a = -incoming_v[1], arcs.accel(v)
    dt = (after[-1][0] - strike) / 60
    span = (p[1] + v[1] * dt + .5 * a[1] * dt**2 - F.TABLE_DEPTH) / (dt * approach)
    split = v[1] / approach
    if not .35 < split < 1.35 or not .35 < span < 1.35:
        return None
    return dict(contact_tick=strike, approach=approach, departure=v[1], split=split, span=span,
                pre=[s[0] for s in before], post=[s[0] for s in after],
                pre_rms=pre_rms, post_rms=post_rms,
                plane_discrepancy_m=p[1] - F.TABLE_DEPTH, duration=dt)


def referee(tape):
    events = tape['events']
    physical = F.M.T.audit(events)
    assert physical['incoming'] and physical['clean'] and physical['detached']
    touch = next(e for e in events if e['kind'] == 'contact' and e['side'] == 1)
    leaves = next(e for e in events if e['kind'] == 'separation' and e.get('collider') == 'learner_racket')
    incoming, departure = -touch['incoming'][1], leaves['velocity'][1]
    return dict(id=tape['shot']['id'], approach=incoming, departure=departure,
                split=departure / incoming, contact_tick=touch['time'] * 60,
                duration_ms=(leaves['time'] - touch['time']) * 1000, **physical)


def run():
    ROOT.mkdir(exist_ok=True)
    manifest = _read(F.ROOT / 'manifest.json')
    nominal = F.target.audit.survey(_read(F.ROOT / 'survey.json'))
    camera = F.M.H.Calibrated(nominal, F.M.J.E.Registration(F.target.calibrate()['checkpoint']))
    assert manifest['survey'] == _hash(F.ROOT / 'survey.json')
    rows = []
    for entry in manifest['packets']:
        path = F.ROOT / entry['file']
        assert _hash(path) == entry['sha256']
        data = _read(path)
        fits = {method: estimate(data['public'], camera, method) for method in ('size', 'projection', 'shared')}
        rows.append(dict(source=entry, fits=fits))
    before_grading = dict(manifest=_hash(F.ROOT / 'manifest.json'), source=_hash(Path(__file__)),
                          rows=rows)
    _write(ROOT / 'ungraded.json', before_grading)
    for row in rows:
        row['referee'] = referee(_read(F.ROOT / row['source']['file'])['referee'])
    stats = {}
    for method in ('size', 'projection', 'shared'):
        selected = [r for r in rows if r['fits'][method] is not None]
        stats[method] = dict(n=len(selected))
        if not selected:
            continue
        fits = [r['fits'][method] for r in selected]
        judge = [r['referee'] for r in selected]
        stats[method].update(
            split=median(r['split'] for r in fits), span=median(r['span'] for r in fits),
            split_median_absolute_error=median(abs(a['split'] - b['split']) for a, b in zip(fits, judge)),
            contact_median_absolute_error_ticks=median(abs(a['contact_tick'] - b['contact_tick'])
                                                      for a, b in zip(fits, judge)),
            span_even=median(a['span'] for a, b in zip(fits, judge) if b['id'] % 2 == 0),
            span_odd=median(a['span'] for a, b in zip(fits, judge) if b['id'] % 2 == 1))
    _write(ROOT / 'summary.json', dict(ungraded=_hash(ROOT / 'ungraded.json'), rows=rows, stats=stats,
                                      referee_median=median(r['referee']['split'] for r in rows)))
    for row in rows:
        print(row['referee']['id'], row['fits'], row['referee']['split'], flush=True)
    print(stats, flush=True)


if __name__ == '__main__':
    run()
