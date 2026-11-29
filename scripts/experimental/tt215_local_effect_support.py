"""Read-only support audit for a release-local direct joint correction."""
from collections import Counter
from pathlib import Path

import numpy as np

from .tt169_contact_finish import public_impulse
from .tt29_rally_physics import BladeIK
from .tt31_ready import centered
from .tt37_opponent import arena
from .tt4_transfer_trial import _hash, _read, _write

DT = 1 / 60
ROOT = Path('artifacts')
TT75 = ROOT / 'tt75/forward-only'
TT203 = ROOT / 'tt203_public_effect/public-calibration.json.gz'
TT199 = ROOT / 'tt199_joint_feedback/native-short.json.gz'
TT208 = ROOT / 'tt208_single_stream/practice.json.gz'
TT40 = ROOT / 'tt40-contact-effect/inverse.json'
TT171 = ROOT / 'tt171_contrastive_motor/causal-cues.json'
OUT = ROOT / 'tt215_local_effect_support/inventory.json'
EPS = .017


def first_delta(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def offer(r):
    d = r['placements']['delivered']
    return d[0] if d else None


def contact_time(o):
    return o['near_contact']['time'] if o is not None and o['near_contact'] else np.inf


def match(x, y):
    i = first_delta(x['actions'], y['actions'])
    a, b = offer(x), offer(y)
    if a is None or b is None or any(a[k] != b[k] for k in ('far_contact', 'near_bounce')):
        return 'not the same actual incoming', i
    if i is None:
        return 'no changed command', i
    t = i * DT
    if t <= a['far_contact']['time'] or t >= min(contact_time(a), contact_time(b)):
        return 'change outside reception', i
    if ([e for e in x['events'] if e['time'] <= t]
            != [e for e in y['events'] if e['time'] <= t]):
        return 'mismatched events at first difference', i
    return 'matched', i


def censored_impulse(xy, poses, onset, *, segment=.092):
    """Extrapolate two independently observed legs across a short blind gap.

    Two fits must physically meet in the gap near the encoder-derived paddle.
    Time, slopes and confidence are independent of referee events.
    """
    t = np.array([a[0] for a in xy])
    if len(t) < 12:
        return None
    t0 = t[0]
    t -= t0
    physical = np.array([a[1] for a in xy])
    g = np.array([0., 0., -9.81])
    z = physical - .5 * t[:, None] ** 2 * g
    A = np.c_[np.ones(len(t)), t]
    P = {round(a / DT): p for a, p in poses}
    choices = []
    for i in range(6, len(t) - 5):
        ll, rr = t[i - 1], t[i]
        if rr - ll > .135 or not (onset + .065 < ll + t0 and rr + t0 < onset + .48):
            continue
        prev = np.arange(max(0, i - 10), i)
        post = np.arange(i, min(len(t), i + 10))
        prev = prev[t[prev] >= ll - segment]
        post = post[t[post] <= rr + segment]
        ix = np.r_[prev, post]
        if min(len(prev), len(post)) < 6 or min(np.ptp(t[prev]), np.ptp(t[post])) < .037:
            continue
        M, N = [np.linalg.lstsq(A[j], z[j], rcond=None)[0] for j in (prev, post)]
        diff, slope = M - N
        if M[1, 1] > -1.2 or np.linalg.norm(slope) < .45:
            continue
        a = float(np.clip(-diff @ slope / (slope @ slope), ll, rr))
        gap = np.linalg.norm(diff + slope * a)
        if gap > .016:
            continue
        fit_err = np.concatenate([A[prev] @ M - z[prev], A[post] @ N - z[post]])
        rmse = float(np.sqrt(np.mean(np.sum(fit_err ** 2, axis=1))))
        single = A[ix] @ np.linalg.lstsq(A[ix], z[ix], rcond=None)[0] - z[ix]
        err = float(np.sqrt(np.mean(np.sum(single ** 2, axis=1))))
        center = .5 * (M[0] + N[0] + a * (M[1] + N[1])) + .5 * g * a * a
        p = P.get(round((a + t0) / DT))
        near = np.inf if p is None else np.linalg.norm(center - p)
        if rmse > .006 or err - rmse < .006 or near >= .123:
            continue
        if not (-1.69 < center[1] < -1.25 and .79 < center[2] < 1.38):
            continue
        cost = rmse + .26 * gap + .027 * near + .04 * (rr - ll)
        choices.append((cost, dict(time=float(a + t0), available=float(t[post[-1]] + t0),
                                   center=center.tolist(), incoming=(M[1] + g * a).tolist(),
                                   outgoing=(N[1] + g * a).tolist(), blind_gap_s=float(rr - ll),
                                   pre_points=len(prev), post_points=len(post),
                                   residual_mm=1000 * rmse, continuity_mm=1000 * float(gap))))
    return min(choices, key=lambda x: x[0])[1] if choices else None


def optical(stream, ik, after, detector):
    """Track the earliest incoming segment in this public camera stream only."""
    rows = stream['public_points']
    xy = [(r['time'], np.asarray(r['point'])) for r in rows if r['point'] is not None]
    past = [(t, p) for t, p in xy if t <= after + 1.e-7]
    # A clean optical inward flight starts after this branch, or may already be in flight.
    seek = [(t, p) for t, p in xy if after - .20 <= t <= after + .43]
    onset = None
    for i in range(3, len(seek)):
        t, p = seek[i]
        t0, p0 = seek[i - 3]
        if .021 <= t - t0 <= .085 and -.99 < p[1] < -.73 and p[2] > .81:
            if (p[1] - p0[1]) / (t - t0) < -1.1:
                onset = t
                break
    if onset is None:
        return None, past
    poses = [(r['tick'] * DT, ik.pose(np.asarray(r['encoders'][:5]))[0])
             for r in stream['decisions'] if onset - .07 <= r['tick'] * DT <= onset + .51]
    window = [(t, p) for t, p in xy if onset - .07 <= t <= onset + .51]
    return detector(window, poses, onset), past


def audited_out(r, o):
    if o['near_contact'] is None:
        return None
    return next((np.asarray(e['velocity']) for e in r['events']
                 if e['kind'] == 'separation' and e.get('collider') == 'learner_racket'
                 and e['time'] >= contact_time(o)), None)


def context(points):
    """Pre-divergence RGB p,v recovered at the latest measured capture."""
    if len(points) < 6:
        return None
    recent = points[-6:]
    t = np.array([p[0] for p in recent])
    u = t - t[-1]
    if .029 < t[-1] - t[0] < .115:
        x = np.array([p[1] for p in recent])
        x[:, 2] += .5 * 9.81 * u ** 2
        s, v = np.linalg.lstsq(np.c_[np.ones(len(u)), u], x, rcond=None)[0]
        return [*s, *v]
    return None


def pose_impulse(row, x, ik):
    """Read post-action attainment from earlier encoders, not a policy feature."""
    decisions = row['forward_observer']['decisions']
    at = [m for m in decisions if m['tick'] * DT <= x['time'] - .010][-3:]
    if len(at) != 3 or any(b['tick'] != a['tick'] + 1 for a, b in zip(at, at[1:])):
        return None
    p, n, J, dN = ik.pose(np.asarray(at[-1]['encoders'][:5]), jacobian=True)
    q, q0 = (np.asarray(at[i]['encoders'][:5]) for i in (-1, 0))
    qdot = (q - q0) / (2 * DT)
    v = np.asarray(x['incoming'], dtype=float).copy()
    elapsed = x['time'] - at[-1]['tick'] * DT
    v[2] += 9.81 * elapsed
    point = np.asarray(x['center']) - v * elapsed
    # Normal-direction velocity of the actual observed in-plane offset.
    # Rotation about the normal cannot alter the normal velocity of that point.
    off = point - p
    normal_speed = (J @ qdot - v) @ n - off @ (dN @ qdot)
    return 2 * max(0., float(normal_speed)) * n


def tracks(stock, changed, ik, detector):
    counts, rows = Counter(), []
    assert stock['cards'] == changed['cards']
    for card, a, b in zip(stock['cards'], stock['rows'], changed['rows'], strict=True):
        state, j = match(a, b)
        counts[state] += 1
        if state != 'matched':
            continue
        t = j * DT
        sa, sb = a['forward_observer'], b['forward_observer']
        ia, pa = optical(sa, ik, t, detector)
        ib, pb = optical(sb, ik, t, detector)
        ca = [m for m in sa['decisions'] if m['tick'] <= j][-1]
        cb = [m for m in sb['decisions'] if m['tick'] <= j][-1]
        if [tuple((ti, *p)) for ti, p in pa] != [tuple((ti, *p)) for ti, p in pb]:
            counts['unequal precommand photon history'] += 1
            continue
        if any(ca[k] != cb[k] for k in ('tick', 'encoders', 'reference')):
            counts['unequal precommand body'] += 1
            continue
        counts['equal public root'] += 1
        oa, ob = offer(a), offer(b)
        ka, kb = audited_out(a, oa), audited_out(b, ob)
        category = 'both paid' if oa['near_landed'] and ob['near_landed'] else (
            'exactly one paid' if oa['near_landed'] or ob['near_landed'] else 'neither paid')
        counts[category] += 1
        lo = dict(release=card['id'], first_diff=j, credit=category,
                  context=context(pa), near_z=[o['receive_line']['xyz'][2] if o['receive_line'] else None
                                               for o in (oa, ob)],
                  actual_contacts=[o['near_contact'] is not None for o in (oa, ob)],
                  measured_kinks=[ia is not None, ib is not None],
                  public_measured_blind_gaps=[None if m is None else m.get('blind_gap_s') for m in (ia, ib)])
        kinks = [ia, ib]
        for hit, kink in zip(lo['actual_contacts'], kinks, strict=True):
            counts['actual contacts'] += hit
            counts['visible actual contacts'] += hit and kink is not None
            counts['spurious kink'] += not hit and kink is not None
        if ia is None or ib is None:
            rows.append(lo)
            continue
        last = int(np.floor(min(ia['time'], ib['time']) / DT))
        if last - j < 4:
            rows.append(lo)
            continue
        u = np.asarray(b['actions'])[j:last, :5] - np.asarray(a['actions'])[j:last, :5]
        # The kinematic descriptor uses achieved q, so cannot run in advance as-is.
        ga, gb = pose_impulse(a, ia, ik), pose_impulse(b, ib, ik)
        dy = np.asarray(ib['outgoing']) - ia['outgoing']
        if ga is None or gb is None:
            rows.append(lo)
            continue
        counts['paired public kinks'] += 1
        if category != 'both paid':
            counts['paired public kinks involving a miss'] += 1
        lo.update(optical_delta=dy.tolist(), dq_proxy=(DT * u.sum(axis=0)).tolist(),
                  delta_descriptor=(gb - ga).tolist(), measured_kink_time=[ia['time'], ib['time']],
                  command_rms=float(np.sqrt(np.mean(u * u))))
        if ka is not None and kb is not None:
            lo.update(audit_delta=(kb - ka).tolist(),
                      public_err=[float(np.linalg.norm(k - v['outgoing']))
                                  for k, v in ((ka, ia), (kb, ib))],
                      public_timing_error_ms=[1000 * abs(m['time'] - contact_time(o))
                                              for m, o in ((ia, oa), (ib, ob))])
        rows.append(lo)
    return dict(counts=dict(counts), rows=rows)


def assess(rows):
    """Released-out diagnostics. Predict differences, never absolute legal reward."""
    rows = [s for s in rows if 'optical_delta' in s and s['context'] is not None]
    if len(rows) < 5:
        return dict(qualified=False, supported=len(rows))
    Y = np.asarray([x['optical_delta'] for x in rows])
    S = np.array([.21, .13, .095, .8, 1.2, 1.4])
    C = np.array([x['context'] for x in rows]) / S
    labels = np.array([x['release'] for x in rows])
    output = dict(support=len(rows), different_releases=len(set(labels.tolist())),
                  concerning_a_miss=sum(x['credit'] != 'both paid' for x in rows))
    weak = np.array([x['credit'] != 'both paid' for x in rows])
    for k, scale in [('dq_proxy', .080), ('delta_descriptor', 1.0)]:
        X = np.array([x[k] for x in rows]) / scale
        for model in ('pooled', 'context'):
            pred, effective = [], []
            for i in range(len(Y)):
                train = labels != labels[i]
                w = (np.exp(-.5 * (np.linalg.norm(C[train] - C[i], axis=1) / 1.5) ** 2)
                     if model == 'context' else np.ones(sum(train)))
                a, b = X[train], Y[train]
                H = np.linalg.solve(a.T @ (w[:, None] * a) + .15 * np.eye(X.shape[1]),
                                    a.T @ (w[:, None] * b))
                pred.append(X[i] @ H)
                effective.append(float(w.sum() ** 2 / (w @ w)))
            output[k + '_' + model] = metric(Y, np.array(pred))
            output[k + '_' + model]['weak_subset'] = metric(Y[weak], np.array(pred)[weak])
            output[k + '_' + model]['effective_release_median'] = float(np.median(effective))
    output['no_effect'] = metric(Y, np.zeros_like(Y))
    output['no_effect']['weak_subset'] = metric(Y[weak], np.zeros_like(Y[weak]))
    output['unfitted_physical'] = metric(Y, np.array([x['delta_descriptor'] for x in rows]))
    output['native_only_audit'] = metric(np.array([x['audit_delta'] for x in rows if 'audit_delta' in x]),
                                        np.array([x['optical_delta'] for x in rows if 'audit_delta' in x]))
    sensor_err = [e for x in rows if 'public_err' in x for e in x['public_err']]
    timing_err = [e for x in rows if 'public_timing_error_ms' in x for e in x['public_timing_error_ms']]
    if sensor_err:
        output['public_outgoing_audit'] = dict(n=len(sensor_err),
                                               median_mps=float(np.median(sensor_err)),
                                               max_mps=float(max(sensor_err)),
                                               median_timing_ms=float(np.median(timing_err)))
    return output


def metric(y, p):
    if not len(y):
        return None
    norm = np.linalg.norm(y - p, axis=1)
    correct = np.sum(y * p, axis=1) > 0
    return dict(mean_vector_error_mps=float(np.mean(norm)), median_vector_error_mps=float(np.median(norm)),
                positive_projection=int(sum(correct)), n=len(norm))


def audit_prior(cal, t199, online):
    bank = cal['donors']
    tt203 = []
    for z, n in zip(cal['rows'], t199['practice'], strict=True):
        assert z['release'] == n['card']['id']
        arms = z['arms']
        for i in range(3):
            ap, am = [arms[f'{s}{i}'] for s in ('p', 'm')]
            r, l = [n['arms'][f'{s}{i}'] for s in ('p', 'm')]
            good = match(r, l)[0] == 'matched'
            scores = [x['score'] for x in (ap, am)]
            aud = [x['native_score_audit'] for x in (ap, am)]
            real = None if any(v is None for v in aud) else aud[0] - aud[1]
            d = None if any(v is None for v in scores) else scores[0] - scores[1]
            two = all(x['source'] == 'observed deflection' for x in (ap, am))
            tt203.append(dict(release=z['release'], axis=i, same_ball_actions=good, kinds=[ap['source'], am['source']],
                              delta=d, audit_delta=real,
                              certified=bool(good and two and real is not None and abs(real) >= EPS)))
    tt208 = []
    for r, l in zip(*(online['streams'][s] for s in ('reward', 'signed')), strict=True):
        assert r['card'] == l['card']
        a, b = r['receipt'], l['receipt']
        state, j = match(a, b)
        good = state == 'matched'
        echo = None if a['echo'] is None or b['echo'] is None else b['echo'] - a['echo']
        ongoing = good and min(a['issued_precontact'], b['issued_precontact']) >= 4
        tt208.append(dict(release=r['card']['id'], causal_probe=ongoing, first_difference=j,
                          measured_echo=echo, mechanically_material=bool(ongoing and echo is not None and abs(echo) >= EPS)))
    summary = {
        'TT203': {'all_probes': len(tt203), 'certified': sum(x['certified'] for x in tt203),
                  'certified_releases': len({x['release'] for x in tt203 if x['certified']}), 'rows': tt203},
        'TT208': {'all_probes': len(tt208), 'eligible_distinct': sum(x['causal_probe'] for x in tt208),
                  'eligible_measured': sum(x['causal_probe'] and x['measured_echo'] is not None for x in tt208),
                  'eligible_material': sum(x['mechanically_material'] for x in tt208), 'rows': tt208}}
    return summary


def main():
    p, q = (TT75 / f'fresh-{k}.json.gz' for k in ('stock', 'dense'))
    stock, changed = _read(p), _read(q)
    with centered(stock['ready']):
        a = arena(protocol='random')
        try:
            ik = BladeIK(a)
            opt = tracks(stock, changed, ik, public_impulse)
            censored = tracks(stock, changed, ik, censored_impulse)
        finally:
            a.close()
    a40 = _read(TT40)
    print('TT75', opt['counts'], 'gap-censored', censored['counts'])
    result = dict(scope='Read-only original-body command, measurement and grading archive, no exchanges or novel outcomes',
                  source_sha256={str(s): _hash(s) for s in (p, q, TT40, TT171, TT199, TT203, TT208)},
                  existing=audit_prior(_read(TT203), _read(TT199), _read(TT208)),
                  TT40=dict(releases=a40['groups'], optical_pairs=len(a40['records'])),
                  TT75=opt, TT75_leave_one_release_out=assess(opt['rows']),
                  TT75_censored=censored, TT75_censored_leave_one_release_out=assess(censored['rows']))
    print('TT75 held', result['TT75_leave_one_release_out'])
    print('TT75 gap-censored held', result['TT75_censored_leave_one_release_out'])
    print('TT203/208', {k: {n: m for n, m in v.items() if n != 'rows'} for k, v in result['existing'].items()})
    _write(OUT, result)


if __name__ == '__main__':
    main()
