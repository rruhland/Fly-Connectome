"""Evaluate a historical warning for TT1820 interior own-half landings."""
from collections import Counter
from math import floor
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import tt1065_rotary_transfer as R, tt1155_practice_archive as P
from . import tt1375_rim_audit as J, tt1730_approach_history as V, tt1781_depth_cue as Q
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1920_short_warning')
TRUTH = ROOT.parent / 'tt1820_rapid_failures' / 'summary.json'
DEVELOPMENT_END = 1543
ROLES = ('onset_camera', 'arrival_camera', 'camera_and_pose', 'landing_proxy')


def public_cues(ticks, arm):
    """Use only public samples available at the first arrival trigger."""
    onset = V.flight(ticks[0]['x'])
    side = np.sign(onset[0])
    for j in range(4, len(ticks)):
        recent = ticks[j-3:j+1]
        if any(t['x'] is None or t['x'][4] >= 0 for t in recent):
            continue
        current = ticks[j]
        sight = np.asarray(current['x'])
        earlier, now = [np.asarray(t['q'][:5]) for t in recent[1::2]]
        centers, _ = J.frame(arm, np.vstack((earlier, now)))
        receive_y = max(-1.39, centers[1, 1] + .04)
        dt = (sight[1] - receive_y) / -sight[4]
        if dt > .1:
            continue

        reference = np.asarray(current['ref'][:5])
        movement = (now - earlier) / 2
        reference_drive = (reference - now) / 4
        controls = np.clip(60 * dt, 0., 6.)
        predicted = now + controls * (movement + reference_drive) / 2
        poses = np.vstack((now, reference, now + controls * movement, predicted))
        blades, normals = J.frame(arm, poses)
        center, normal = blades[-1], normals[-1]
        blade_velocity = (centers[1] - centers[0]) * 30
        wait = max(0., (sight[1] - center[1]) / -sight[4])
        ball = sight[:3] + wait * sight[3:] + wait**2 * np.array([0., 0., -4.905])
        incoming = sight[3:] + np.array([0., 0., -9.81 * wait])
        departure = incoming + 1.75 * ((blade_velocity - incoming) @ normal) * normal
        discriminant = departure[2]**2 + 19.62 * (ball[2] - .78)
        flight_time = (departure[2] + np.sqrt(max(0., discriminant))) / 9.81
        landing = ball[1] + departure[1] * flight_time

        flight = V.flight(sight)
        camera = np.r_[sight[[0, 3]] * side, sight[[1, 2, 4, 5]],
                       flight[[0, 3]] * side, flight[[1, 2, 4, 5]]]
        return j, dict(onset_camera=onset, arrival_camera=camera,
                       camera_and_pose=np.r_[camera, normals[:, 2], blade_velocity[1:]],
                       landing_proxy=np.array([landing]))
    return None, dict(onset_camera=onset)


def collect(plan):
    labels = {r['prefix']: r for r in _read(TRUTH)['rows']}
    arm = R.Arm()
    rows, seen = [], set()
    for panel, slot, path in plan['sources']:
        for point in _read(Path(path))['points']:
            for prior in list(Q.B.point_rows(point, slot, str(panel)))[1:]:
                prefix = prior['prefix']
                if prefix in seen:
                    continue
                seen.add(prefix)
                row = labels[prefix]
                assert panel == row['panel'] and prior['paid'] == row['paid']
                ticks = point['windows'][prior['leg']]['ticks']
                issue, cues = public_cues(ticks, arm)
                lead = row['dt'] - issue if issue is not None and 'dt' in row else None
                assert lead is None or lead > 0, prefix
                rows.append(dict(panel=panel, launch=prior['launch'], prefix=prefix,
                                 release=P.finger(point['shot']), issue=issue, lead=lead, touch=row.get('dt'),
                                 target=row['contact'] == 'inside' and row.get('terminal') == 'own_half',
                                 paid=row['paid'], contact=row['contact'], cues=cues))
    assert seen == labels.keys()
    return rows


def predict(train, test, key):
    train_x, test_x = [np.array([r['cues'][key] for r in sample]) for sample in (train, test)]
    mean = train_x.mean(0)
    deviation = np.maximum(train_x.std(0), 1e-5)
    x, z = [np.c_[np.ones(len(v)), (v - mean) / deviation] for v in (train_x, test_x)]
    y = np.array([r['target'] for r in train])

    def objective(w):
        linear = x @ w
        loss = np.mean(np.logaddexp(0., linear) - y * linear) + .05 * (w[1:] @ w[1:])
        gradient = (x.T @ (expit(linear) - y)) / len(y) + .1 * np.r_[0., w[1:]]
        return loss, gradient

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    assert fit.success
    return expit(x @ fit.x), expit(z @ fit.x)


def auc(y, score):
    if not np.any(y) or np.all(y):
        return None
    delta = score[y, None] - score[None, ~y]
    return float(np.mean((delta > 0) + .5 * (delta == 0)))


def counts(rows, warned):
    selected = [r for r, flag in zip(rows, warned, strict=True) if flag]
    return dict(n=len(selected), target=sum(r['target'] for r in selected),
                wins=sum(r['paid'] for r in selected),
                other_losses=sum(not (r['target'] or r['paid']) for r in selected))


def grade(rows, score, warned, role):
    target = np.array([r['target'] for r in rows])
    time_key = 'touch' if role == 'onset_camera' else 'lead'
    lead = [r[time_key] for r, flag in zip(rows, warned, strict=True) if flag and r['target']]
    return dict(all=counts(rows, np.ones(len(rows), bool)), auc=auc(target, score),
                brier=float(np.mean((score - target)**2)), warned=counts(rows, warned),
                quiet=counts(rows, ~warned), target_alert_lead_ms=[float(x * 1000 / 60) for x in lead])


def intervals(rows, baseline, proxy, warned):
    """Resample whole physical launches to preserve within-launch dependence."""
    _, launch = np.unique([r['launch'] for r in rows], return_inverse=True)
    groups = [np.flatnonzero(launch == i) for i in range(launch.max() + 1)]
    y = np.array([r['target'] for r in rows])
    rng = np.random.default_rng(1920)
    deltas, risks = [], []
    for sample in rng.integers(len(groups), size=(2000, len(groups))):
        ix = np.concatenate([groups[i] for i in sample])
        a, b = auc(y[ix], baseline[ix]), auc(y[ix], proxy[ix])
        if a is not None:
            deltas.append(b - a)
        flag = warned[ix]
        if flag.any():
            risks.append(np.mean(y[ix][flag]))
    return dict(auc_gain=np.percentile(deltas, [2.5, 97.5]).tolist(),
                warned_target_risk=np.percentile(risks, [2.5, 97.5]).tolist(),
                bootstrap_draws_with_alerts=len(risks))


def evaluate(rows):
    held = [r for r in rows if r['panel'] > DEVELOPMENT_END]
    launches, releases = [{r[key] for r in held} for key in ('launch', 'release')]
    train = [r for r in rows if r['panel'] <= DEVELOPMENT_END and r['launch'] not in launches
             and r['release'] not in releases]
    assert all(all(k in r['cues'] for k in ROLES) for r in train + held)
    summaries, scores, flags = {}, {}, {}
    for role in ROLES:
        development, scores[role] = predict(train, held, role)
        legal = sorted(p for r, p in zip(train, development, strict=True) if r['paid'])
        limit = legal[-1 - floor(.05 * len(legal))]
        flags[role] = scores[role] > limit
        summaries[role] = dict(threshold=float(limit),
                               development=grade(train, development, development > limit, role),
                               held=grade(held, scores[role], flags[role], role))
    # This retrospective ranking comparison holds the number of held alerts constant.
    budget = int(sum(flags['landing_proxy']))
    panel_reports = {}
    for panel in sorted({r['panel'] for r in held}):
        indices = np.array([i for i, r in enumerate(held) if r['panel'] == panel])
        panel_reports[panel] = {role: grade([held[i] for i in indices], scores[role][indices],
                                            flags[role][indices], role) for role in ROLES}
    matched = {role: counts(held, np.isin(np.arange(len(held)), np.argsort(-scores[role])[:budget]))
               for role in ROLES}
    return dict(train=len(train), held=len(held), train_launches=len({r['launch'] for r in train}),
                held_launches=len(launches), models=summaries, panels=panel_reports,
                matched_alert_count=matched,
                intervals=intervals(held, scores['arrival_camera'], scores['landing_proxy'], flags['landing_proxy']),
                held_rows=[dict({k: v for k, v in r.items() if k != 'cues'},
                                scores={role: float(scores[role][i]) for role in ROLES},
                                alerts={role: bool(flags[role][i]) for role in ROLES})
                           for i, r in enumerate(held)])


def run():
    plan = _read(Q.PLAN)
    assert all(_hash(Path(k)) == value for k, value in plan['pins'].items())
    rows = collect(plan)
    result = evaluate(rows)
    result['archived'] = dict(n=len(rows), classes=dict(Counter(r['contact'] for r in rows)),
                              target=sum(r['target'] for r in rows), wins=sum(r['paid'] for r in rows),
                              min_contact_lead_ms=min(r['lead'] for r in rows if r['lead'] is not None) * 1000 / 60)
    pins = [Path(__file__), TRUTH, Q.PLAN, Path(Q.__file__), Path(Q.B.__file__), Path(P.__file__),
            Path(J.__file__), Path(R.__file__), Path(V.__file__), R.MODEL]
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in pins}
    ROOT.mkdir(exist_ok=True)
    _write(ROOT / 'summary.json', result)
    for role, report in result['models'].items():
        print(role, report['held'])
    print(result['archived'], result['matched_alert_count'], result['intervals'])


if __name__ == '__main__':
    sys.setrecursionlimit(4000)
    run()
