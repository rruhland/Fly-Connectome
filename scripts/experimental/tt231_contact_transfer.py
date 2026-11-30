"""Fit a common contact law from public geometry, then hold out own releases.

This module never loads partner state, requests, referee events or scores.
Release identifiers partition records only and never enter model features.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic, process_time
from types import FunctionType

import numpy as np
from scipy.optimize import lsq_linear

from .tt4_transfer_trial import _hash, _read, _write
from . import tt231_other_contact as acquisition

ROOT = acquisition.ROOT
PLAN = ROOT / 'analysis.protocol.json'
HELD = Path('artifacts/tt75/forward-only/fresh-stock.json.gz')
G = np.array([0., 0., -9.81])


def freeze():
    spec = dict(schema='tt231_common_contact_law_v1',
        sources={str(p): _hash(p) for p in [Path(__file__), acquisition.PLAN, HELD,
                  Path('scripts/experimental/tt57_visual_intent.py'),
                  Path('scripts/experimental/tt29_rally_physics.py')]},
        public_features='Ball kink geometry from past+delayed RGB positions only; prior/current far RGB estimates paddle position/normal/velocity. Own encoders+known kinematics estimate own position/normal/velocity. No native contact phase, private partner state or target. Release IDs partition training/held only.',
        detector=dict(points_each_side=6, max_blind_gap_s=.135, max_leg_s=.092,
                      min_leg_span_s=.037, max_leg_rmse_m=.006, max_meeting_error_m=.016,
                      min_reversal_speed_mps=.85, suppression_s=.18),
        geometry=dict(causal_frames=3, max_age_s=.11, max_patch_center_m=.14,
                      max_disk_fit_residual=.08),
        learning='Two bounded coefficients: normal relative-velocity impulse multiplier[0,3] and tangent relative-velocity multiplier[0,1]. Nonnegative linear least squares; one total weight per physical interaction. No BP, no tuning. Specular baseline(2,0), own-only, far-only, pooled. All usable far/own practice contacts retained irrespective payoff.',
        qualification='At least12 supported far interactions across>=3 releases; at least12 own practice and12 disjoint held own contacts. Far-only or pooled must reduce held own mean velocity-vector error>=15% against BOTH own-only and unfitted specular baseline, without worse90th percentile. No model/threshold selection afterward. A pass supports a small prospective real motor-choice test, not automatic whole-course deployment.',
        limitation='Unobserved spin, axial paddle twist, finite-mass mounting and disk fit uncertainty can make the same two-coefficient law invalid. Actual post-action own attainment is diagnostic only; candidate-predicted body geometry must replace it in any subsequent controller.')
    if PLAN.exists() and _read(PLAN) != spec:
        raise ValueError('Changed frozen analysis')
    _write(PLAN, spec)
    print('analysis sealed', _hash(PLAN), flush=True)


def kinks(sensor):
    """Two independent optical legs meeting across a censored reversal."""
    rows = np.asarray(sensor)
    rows = rows[np.isfinite(rows).all(axis=1)]
    choices = []
    if len(rows) < 12:
        return []
    t0 = rows[0, 0]
    t = rows[:, 0]-t0
    physical = rows[:, 1:4]
    z = physical-.5*t[:, None]**2*G
    A = np.c_[np.ones(len(t)), t]
    for i in range(6, len(t)-5):
        ll, rr = t[i-1], t[i]
        if not 0 < rr-ll <= .135:
            continue
        prev = np.arange(max(0, i-12), i)
        post = np.arange(i, min(i+12, len(t)))
        prev = prev[t[prev] >= ll-.092]
        post = post[t[post] <= rr+.092]
        if min(len(prev), len(post)) < 6 or min(np.ptp(t[prev]), np.ptp(t[post])) < .037:
            continue
        M, N = [np.linalg.lstsq(A[j], z[j], rcond=None)[0] for j in (prev, post)]
        if M[1, 1]*N[1, 1] >= 0 or min(abs(M[1, 1]), abs(N[1, 1])) < .85:
            continue
        diff, slope = M-N
        at = float(np.clip(-diff@slope/(slope@slope), ll, rr))
        meet = float(np.linalg.norm(diff+slope*at))
        error = np.r_[A[prev]@M-z[prev], A[post]@N-z[post]]
        rmse = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        center = .5*(M[0]+N[0]+at*(M[1]+N[1]))+.5*G*at**2
        if meet > .016 or rmse > .006 or center[2] < .79:
            continue
        if center[1] < -1.25 and M[1, 1] < -.85:
            kind = 'own'
        elif center[1] > .45 and M[1, 1] > .85:
            kind = 'other'
        else:
            continue
        choices.append(dict(time=at+t0, available=float(t[post[-1]]+t0),
            kind=kind, center=center.tolist(), incoming=(M[1]+G*at).tolist(),
            outgoing=(N[1]+G*at).tolist(), rmse_m=rmse,
            continuity_m=meet, blind_gap_s=float(rr-ll),
            cost=rmse+.26*meet+.04*(rr-ll)))
    kept = []
    for row in sorted(choices, key=lambda x: x['cost']):
        if all(abs(row['time']-r['time']) >= .18 for r in kept):
            kept.append(row)
    return sorted(kept, key=lambda x: x['time'])


def public_geometry(background):
    from . import tt57_visual_intent as disk
    # Exact existing visual fitting rule with the wider fixed crop origin.
    # A copied function namespace avoids modifying a shared module/global.
    namespace = dict(disk.geometry.__globals__)
    namespace['PP'] = np.tile(np.array([191.5, 143.5])-np.array([40., 25.]), (2, 1))
    return FunctionType(disk.geometry.__code__, namespace), background


def far_body(raw, kink, fitter, background):
    times = raw['tick']/60
    ix = np.flatnonzero((times <= kink['time']+1.e-9) &
                        (times >= kink['time']-.11))[-3:]
    if len(ix) != 3:
        return None, 'fewer than3 prior/current frames'
    positions, normals = [], []
    fit = None
    residuals = []
    for i in ix:
        feature, fit = fitter(raw['rgb'][i], background, fit)
        if feature is None:
            return None, 'unsupported visual disk'
        if feature[10] > .08:
            return None, 'large visual disk residual'
        n = np.array([fit[0], -1., fit[1]])
        n /= np.linalg.norm(n)
        positions.append(feature[:3])
        normals.append(n)
        residuals.append(float(feature[10]))
    dt = times[ix]-kink['time']
    B = np.c_[np.ones(3), dt]
    c, v = np.linalg.lstsq(B, positions, rcond=None)[0]
    n, ndot = np.linalg.lstsq(B, normals, rcond=None)[0]
    n /= np.linalg.norm(n)
    ndot -= (ndot@n)*n
    off = np.asarray(kink['center'])-c
    if np.linalg.norm(off) > .14:
        return None, 'visual blade does not meet optical kink'
    angular = np.cross(n, ndot)
    u = v+np.cross(angular, off)
    return dict(normal=n.tolist(), velocity=u.tolist(), center=c.tolist(),
                normal_rate=ndot.tolist(), center_velocity=v.tolist(),
                observed_frames=raw['tick'][ix].tolist(),
                disk_residuals=residuals, patch_radius_m=float(np.linalg.norm(off))), 'supported'


def own_body(kink, times, q, ik):
    j = np.searchsorted(times, kink['time'], side='right')-1
    if j < 2 or times[j]-times[j-2] > .051 or kink['time']-times[j] > .025:
        return None
    at = q[j, :5]
    qdot = (q[j, :5]-q[j-2, :5])/(times[j]-times[j-2])
    p, n, J, DN = ik.pose(at, jacobian=True)
    elapsed = kink['time']-times[j]
    p = p+elapsed*(J@qdot)
    n = n+elapsed*(DN@qdot)
    n /= np.linalg.norm(n)
    off = np.asarray(kink['center'])-p
    if np.linalg.norm(off) > .14:
        return None
    velocity = J@qdot+np.cross(np.cross(n, DN@qdot), off)
    return dict(normal=n.tolist(), velocity=velocity.tolist(), center=p.tolist(),
                patch_radius_m=float(np.linalg.norm(off)))


def design(row):
    vin = np.asarray(row['incoming'])
    n = np.asarray(row['body']['normal'])
    relative = np.asarray(row['body']['velocity'])-vin
    normal = (relative@n)*n
    tangent = relative-normal
    return np.stack((normal, tangent), axis=-1)


def fit(rows):
    X = np.concatenate([design(r) for r in rows], axis=0)
    y = np.concatenate([np.asarray(r['outgoing'])-r['incoming'] for r in rows])
    return lsq_linear(X, y, bounds=([0., 0.], [3., 1.])).x


def metric(rows, coefficients):
    pred = np.array([np.asarray(r['incoming'])+design(r)@coefficients for r in rows])
    y = np.array([r['outgoing'] for r in rows])
    error = np.linalg.norm(pred-y, axis=1)
    by_release = []
    for release in sorted({r['release'] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r['release'] == release]
        by_release.append(dict(release=release, n=len(ix), mean_error_mps=float(error[ix].mean())))
    return dict(coefficients=coefficients.tolist(), n=len(rows),
        mean_vector_error_mps=float(error.mean()), median_vector_error_mps=float(np.median(error)),
        p90_vector_error_mps=float(np.percentile(error, 90)), equal_release_mean_mps=float(np.mean([r['mean_error_mps'] for r in by_release])),
        per_release=by_release)


def analyze():
    spec = _read(PLAN)
    if any(_hash(Path(p)) != h for p, h in spec['sources'].items()):
        raise ValueError('Changed sealed TT231 analysis')
    receipt = _read(acquisition.RECEIPT)
    if not receipt['complete']:
        raise ValueError('Wait for bounded acquisition to complete')
    wall, cpu = monotonic(), process_time()
    raws = []
    for r in receipt['rows']:
        if not (r['exact_actions'] and r['exact_event_prefix']):
            raise ValueError('Cached optical alignment is not certified')
        p = Path(r['public_learning_file'])
        if _hash(p) != r['learning_sha256']:
            raise ValueError('Changed actual public camera receipt')
        with np.load(p) as z:
            raw = {k: z[k].copy() for k in z.files}
        raw['release'] = r['release']
        raw['source_index'] = r['index']
        raws.append(raw)
    # A fixed camera background estimated from public training RGB only.
    selected = np.concatenate([r['rgb'][::max(1, len(r['rgb'])//20)] for r in raws])
    background = np.median(selected, axis=0).astype(np.uint8)
    fitter, _ = public_geometry(background)
    counters, rows = Counter(), []
    for raw in raws:
        for kink in kinks(raw['sensor']):
            counters['practice optical '+kink['kind']] += 1
            if kink['kind'] == 'other':
                body, reason = far_body(raw, kink, fitter, background)
                counters['far geometry '+reason] += 1
                if body is not None:
                    rows.append(dict(kink, body=body, release=raw['release'], source_index=raw['source_index']))
    far = [r for r in rows if r['kind'] == 'other']
    out = dict(schema='tt231_common_contact_law_v1', analysis_protocol_sha256=_hash(PLAN),
        acquisition_protocol_sha256=_hash(acquisition.PLAN),
        acquisition_cpu_seconds=receipt['cpu_seconds'], acquisition_wall_seconds=receipt['wall_seconds'],
        actual_controls=receipt['actual_controls'], actual_stereo_pairs=receipt['actual_stereo_pairs'],
        inventory=dict(counters), supported_far_contacts=len(far),
        supported_far_releases=len({r['release'] for r in far}),
        far_measurements=far, native_actions_changed=0, newly_generated_returns=0)
    if len(far) < 12 or len({r['release'] for r in far}) < 3:
        out['status'] = 'unsupported_other_body_geometry_stop_before_fitting'
    else:
        from .tt29_rally_physics import BladeIK
        from .tt31_ready import centered
        from .tt37_opponent import arena
        with np.load(acquisition.BALLS) as z:
            groups, sensor, q = z['groups'], z['sensor'], z['encoders']
            train = []
            # Source IDs partition only, never enter the regression design.
            public_held = _read(HELD)
            with centered(public_held['ready']):
                installation = arena(protocol='random')
                try:
                    ik = BladeIK(installation)
                    for raw in raws:
                        ix = ((groups[:, 0] == raw['release']) &
                              (groups[:, 1] == raw['source_index']) &
                              (sensor[:, 0] <= raw['sensor'][-1, 0]+1.e-9))
                        for kink in kinks(sensor[ix]):
                            if kink['kind'] != 'own':
                                continue
                            body = own_body(kink, sensor[ix, 0], q[ix], ik)
                            if body:
                                train.append(dict(kink, body=body, release=raw['release']))
                    held = []
                    train_releases = {r['release'] for r in raws}
                    for card, r in zip(public_held['cards'], public_held['rows'], strict=True):
                        if card['id'] in train_releases:
                            continue
                        public = r['forward_observer']
                        samples = np.array([[p['time'], *(p['point'] if p['point'] is not None else [np.nan]*3)]
                                            for p in public['public_points']])
                        times = np.array([d['tick']/60 for d in public['decisions']])
                        enc = np.array([d['encoders'] for d in public['decisions']])
                        for kink in kinks(samples):
                            if kink['kind'] != 'own':
                                continue
                            body = own_body(kink, times, enc, ik)
                            if body:
                                held.append(dict(kink, body=body, release=card['id']))
                finally:
                    installation.close()
        out.update(own_practice_contacts=len(train), held_own_contacts=len(held),
                   held_own_releases=len({r['release'] for r in held}))
        if min(len(train), len(held)) < 12:
            out['status'] = 'insufficient_own_comparison_stop'
        else:
            models = {'specular': np.array([2., 0.]), 'own_only': fit(train),
                      'other_only': fit(far), 'pooled': fit(train+far)}
            scores = {k: metric(held, v) for k, v in models.items()}
            out['held_own_models'] = scores
            baseline = min(scores[k]['mean_vector_error_mps'] for k in ('specular', 'own_only'))
            tail = min(scores[k]['p90_vector_error_mps'] for k in ('specular', 'own_only'))
            passed = [k for k in ('other_only', 'pooled')
                      if scores[k]['mean_vector_error_mps'] <= .85*baseline
                      and scores[k]['p90_vector_error_mps'] <= tail]
            out.update(qualified_models=passed, status='held_transfer_pass' if passed else 'held_transfer_failed_stop',
                       own_practice_measurements=train, held_own_measurements=held)
    out.update(analysis_cpu_seconds=process_time()-cpu, analysis_wall_seconds=monotonic()-wall)
    _write(ROOT/'transfer.json', out)
    print(out['status'], out['inventory'], 'far', len(far), flush=True)
    if 'held_own_models' in out:
        print(out['held_own_models'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'analyze'))
    args = parser.parse_args()
    freeze() if args.mode == 'plan' else analyze()
