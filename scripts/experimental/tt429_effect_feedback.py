"""Reusable public-sensor and physically paired response pieces for the TT429 active block design.

Archive screening can use an extrapolated reference plane. The motor functions below do not.
No simulator, trajectory search, scorer, or replay is invoked by this module.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import tt395_optical_board as board
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt429_effect_feedback')
CENSUS = ROOT / 'archive-census.json'
ARCHIVES = tuple(Path('artifacts') / f for f in (
    'tt408_central_accrual/held-accrued.json.gz',
    'tt411_central_course/held-final.json.gz',
    'tt412_combined_course/central/held-trained.json.gz',
    'tt419_signed_motor/held-zero.json.gz',
))
DT = 1 / 60
HORIZON = 3
H = HORIZON * DT
# Evaluator-only labels, never used to generate a target for the motor.
AUDIT_X = .16
AUDIT_Z = (.95, 1.10)
AUDIT_Y = -1.48
TASK_SCALE = np.array([.018, .023, .018, .092, .083, .023, .024, .020])
# This is a broad regularization scale for action identification, not a physical setpoint.
NORM_RATE = 4.


def coherent_approach(x, previous):
    """An early current/past-observation gate. Fit the actual family support separately."""
    return (x is not None and previous is not None
            and -.87 < x[1] < -.65 and -4.8 < x[4] < -2.15
            and previous[4] < -1. and previous[1] < -.54 and x[5] > .08)


def audit_family(x):
    """An enrollment predicate only, not an input to a feedback actor."""
    tau = (AUDIT_Y - x[1]) / x[4]
    lateral = float(x[0] + tau * x[3])
    height = float(x[2] + tau * x[5] - 4.905 * tau * tau)
    return (abs(lateral) <= AUDIT_X and AUDIT_Z[0] < height < AUDIT_Z[1]), (lateral, height, float(tau))


def relative_key(x, previous, paddle):
    """Current sight, one older optically measured motion, and measured blade translation.

    No time-to-intercept or predicted position is present. The depth term is a measured
    separation in the cameras' common coordinates. Values are normalized for ridge fitting.
    """
    x, previous, paddle = map(np.asarray, (x, previous, paddle))
    gap = x[1] - paddle[1]
    dv = x[3:] - previous[3:]
    return np.clip(np.r_[1., gap / .65, (x[2] - 1.) / .22, x[3] / 1.6,
                         (x[4] + 3.7) / 1.4, x[5] / 1.8, dv / .7], -3., 3.)


def blade_values(mapper, q):
    v = mapper.predict(q)[0].copy()
    v[3:] *= 1. if v[4] >= 0. else -1.
    return v


def blade_jacobian(mapper, q):
    """Five current optical-pose coordinates over the five installed arm controls."""
    q = np.asarray(q)
    basis = np.eye(len(q))[:5, :] * .002
    d = mapper.predict(np.r_[q[None] + basis, q[None] - basis])
    d[:, 3:] *= np.where(d[:, 4, None] >= 0., 1., -1.)
    return ((d[:5, [0, 1, 2, 3, 5]] - d[5:, [0, 1, 2, 3, 5]]) / .004).T


def state_key(home, q, rate, ref):
    return np.r_[1., (q[:5] - home[:5]) / .70, rate[:5] / NORM_RATE, (ref[:5] - q[:5]) / .22]


@dataclass(frozen=True)
class Effect:
    """Local achieved change after an actual short signed pulse.

    state -> next achieved (q_h - q, H * qdot_h), with ordinary stock dynamics.
    control -> this same achieved change, not a reference target or private plant response.
    """
    drift: np.ndarray
    act: np.ndarray
    singular: np.ndarray
    directions: int

    def anchor(self, key):
        return np.asarray(key) @ self.drift


def fit_effect(key, plus_u, minus_u, plus, minus, releases=None):
    """Use only physically paired opposite commands to identify action effect.

    Each example has identical public/native history before the pulse. Outcome vectors
    include the encoders at the same later clock on both real limbs. The separate
    midpoint fit estimates natural achieved drift, not the effect of extra commands.
    """
    key, plus_u, minus_u, plus, minus = map(np.asarray, (key, plus_u, minus_u, plus, minus))
    if key.ndim != 2 or plus_u.ndim != 2 or plus_u.shape[1] != 5 or plus.shape != (len(key), 10):
        raise ValueError('Expected paired five-axis actual pulses and ten achieved encoder effects')
    if minus_u.shape != plus_u.shape or minus.shape != plus.shape or len(key) != len(plus_u):
        raise ValueError('Matched signs must share every original source and actual control clock')
    if not all(np.isfinite(v).all() for v in (key, plus_u, minus_u, plus, minus)):
        raise ValueError('A missing achieved effect is not a zero-response label')
    if releases is None:
        w = np.ones(len(key))
    else:
        _, counts, n = np.unique(releases, return_inverse=True, return_counts=True)
        w = 1. / n[counts]
    du = .5 * (plus_u - minus_u)
    dy = .5 * (plus - minus)
    d = np.linalg.svd(np.sqrt(w[:, None]) * du, compute_uv=False)
    action = np.linalg.solve(du.T @ (w[:, None] * du) + .015 * np.eye(5), du.T @ (w[:, None] * dy))
    center = .5 * (plus + minus) - .5 * (plus_u + minus_u) @ action
    drift = np.linalg.solve(key.T @ (w[:, None] * key) + .025 * np.eye(key.shape[1]),
                            key.T @ (w[:, None] * center))
    return Effect(drift, action, d, int(np.linalg.matrix_rank(du)))


def deadband(err, radius):
    return np.sign(err) * np.maximum(0., np.abs(err) - radius)


def smooth(value):
    v = np.clip(value, 0., 1.)
    return v * v * (3. - 2. * v)


def request(ball, paddle, relative_offset, stable_normal, depth_lane, drive, position_width, gains):
    """Produce a target short-horizon optical body effect, with no time-indexed trace.

    relative_offset is the current desired visible (ball minus blade) residual on x,z,
    learned from attainable paid motions. stable_normal is chosen once at early public
    approach and then held. depth_lane and drive come from physically earned bodies.
    """
    lateral_z = np.asarray(ball)[[0, 2]] - paddle[[0, 2]] - relative_offset
    error = np.array([lateral_z[0], depth_lane - paddle[1], lateral_z[1]])
    outside = deadband(error, position_width)
    gap = float(ball[1] - paddle[1])
    # Drive has a plateau in measured separation. It is not a at-time-of-impact impulse.
    drive_on = smooth((.38 - gap) / .14) * smooth((gap + .104) / .074)
    vb = np.array([0., drive[0], drive[1]]) * drive_on
    vb += gains[1] * outside
    dv = np.clip(gains[0] * outside + H * np.array([0., drive[0], drive[1]]) * drive_on,
                 [-.030, -.042, -.032], [.030, .044, .038])
    orient = np.clip(gains[2] * (stable_normal - paddle[[3, 5]]), -.078, .078)
    return np.r_[dv, orient, H * np.clip(vb, -1.4, 1.4)]


def decode(effect, key, jacobian, target, ref, stride, lower, upper, damping=.055):
    """One bounded signed-rate response, not a sequence, candidate, or movement search."""
    B = np.zeros((8, 10))
    B[:5, :5] = jacobian
    B[5:, 5:] = jacobian[:3]
    M = (B @ effect.act.T) / TASK_SCALE[:, None]
    y = (target - B @ effect.anchor(key)) / TASK_SCALE
    lo = np.maximum(-.8, (lower[:5] - ref[:5]) / stride[:5])
    hi = np.minimum(.8, (upper[:5] - ref[:5]) / stride[:5])
    K = M.T @ M + damping * np.eye(5)
    rhs = M.T @ y
    u = np.clip(np.linalg.solve(K, rhs), lo, hi)
    # A few projected corrections handle bounds in the static inverse; no time unrolling.
    eta = 1. / max(1e-9, np.linalg.norm(K, ord='fro'))
    for _ in range(3):
        u = np.clip(u + eta * (rhs - K @ u), lo, hi)
    return u


def census():
    """Read-only archive inventory and achieved-body statistics for the design."""
    all_ids = set()
    cases, scopes = [], []
    model = board.BodyMap()
    for path in ARCHIVES:
        tape = _read(path)
        tally = Counter()
        for row in tape['rows']:
            launch = row['shot']['id']
            if launch in all_ids:
                raise ValueError('A practice release is represented twice in this census')
            all_ids.add(launch)
            s = row['tt386']['sensor']
            poses = model.predict([v[2] for v in s])
            poses[:, 3:] *= np.where(poses[:, 4, None] >= 0., 1., -1.)
            offers = {o['leg']: o for o in row['placements']['delivered']}
            for leg, e in offers.items():
                tally['actually_delivered'] += 1
                landed = bool(e['near_landed'])
                hit = e['near_contact']
                lo = max(1, int(e['near_bounce']['time'] / DT) - 3)
                hi = min(len(s), int(hit['time'] / DT) if hit else lo + 28)
                tick = next((j for j in range(lo, hi) if coherent_approach(s[j][1], s[j-1][1])), None)
                if tick is None:
                    tally['no_early_optical_cue'] += 1
                    continue
                in_family, audited = audit_family(s[tick][1])
                if not in_family:
                    tally['outside_interior_band'] += 1
                    continue
                tally['inside_interior_band'] += 1
                tally['paid'] += landed
                tally['touched_without_payment'] += bool(hit and not landed)
                end = min(len(s)-1, int(hit['time'] / DT)) if hit else None
                actual = None
                if end is not None and end >= 4:
                    forward_up = (poses[end, :3] - poses[end-3, :3]) / (3 * DT)
                    angle = np.degrees(np.max(np.arccos(np.clip(poses[end-4:end+1, 3:] @ poses[end, 3:], -1., 1.))))
                    actual = dict(pose=poses[end].tolist(),velocity=forward_up.tolist(),sweep_deg=float(angle),
                                  camera_to_hit_ms=1000*(hit['time']-tick*DT))
                cases.append(dict(release=launch, leg=leg, source=str(path), cue_clock=tick,
                                  public_cue=s[tick][1], public_projected_audit_only=list(audited),
                                  paid=landed, powered=landed and leg+1 in offers, touched=bool(hit),
                                  near_contact_optical_body_estimate=actual))
        scopes.append(dict(path=str(path),sha256=_hash(path),counts=dict(tally)))
    counts=Counter()
    cols={'paid': [], 'touched_unpaid': []}
    for x in cases:
        k='paid' if x['paid'] else 'touched_unpaid' if x['touched'] else 'untouched'
        counts[k]+=1
        v=x['near_contact_optical_body_estimate']
        if v and k in cols:
            cols[k].append([v['velocity'][1],v['velocity'][2],v['sweep_deg'],v['pose'][5],v['camera_to_hit_ms']])
    summary={}
    for k,values in cols.items():
        v=np.asarray(values); modest=(np.abs(v[:,0])<.65)&(np.abs(v[:,1])<.60)
        summary[k]=dict(p10_median_p90=np.quantile(v,[.1,.5,.9],axis=0).tolist(),
                        modest_speed=int(modest.sum()),modest_speed_and_below_four_deg_sweep=int(np.sum(modest&(v[:,2]<4.))))
    d=dict(archive= scopes, arch_releases=len(all_ids), inside_releases=len({v['release'] for v in cases}),
           counts=dict(counts), motion_fields=['forward_mps','vertical_mps','face_sweep_deg_last_four_ticks',
                                              'face_normal_z','lead_ms'],
           optical_model_sha256=_hash(board.MAP), optical_body=summary, cases=cases,
           note='Archived intent-only population and approximate optical body estimates. No new physical trial. '
                'The audit projection is not a motor input. Painted pose calibration uncertainty remains.')
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(CENSUS,d)
    print('TT429 census',len(cases),d['inside_releases'],d['counts'],summary,flush=True)
    return d


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('census',))
    if parser.parse_args().stage=='census':census()
