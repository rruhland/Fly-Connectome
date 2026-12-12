"""Rehearse left-to-right transfer of measured precontact correction effects."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt395_optical_board as optical
from . import tt639_archive_model as archive
from . import tt641_experience as experience
from . import tt653_body_feedback as feedback
from . import tt655_factored_feedback as drive_model
from . import tt656_feedback_rollout as rollout
from . import tt666_active_demonstrations as practice
from . import tt752_bounded_response as allocation
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt890_contact_frame')
PLAN = ROOT / 'protocol.json'
CAP = 100.0
CUT = 10
GRAVITY = np.array([0., 0., -9.81])
UP = np.array([0., 0., 1.])
SCALE = np.array([.035, .035, .60, .18])
FEATURE_SCALE = np.array([.075, .075, 3., .80, 1.20])
ROLES = ('incumbent', 'joint_residual', 'contact_effect', 'reverse_effect')
RESPONSE = allocation.H.MODEL


@lru_cache(maxsize=None)
def read(path):
    return _read(Path(path))


def point(path, index=0):
    saved = read(path)
    return saved['point'] if 'point' in saved else saved['points'][index]


def project(x, depth):
    time = (depth - x[1]) / x[4]
    return time, x[:3] + x[3:] * time + .5 * GRAVITY * time**2


def cue(window):
    return project(np.array(window['ticks'][0]['x']), -1.53)[1][0]


def public_sample(window):
    x = window['ticks'][CUT]['x']
    if x is None or x[4] >= -.85:
        return
    x = np.array(x)
    _, crossing = project(x, -1.53)
    phase = project(x, -1.50)[0] * 60.
    if not 1. <= phase <= 9.:
        return
    side = 1. if cue(window) > 0. else -1.
    features = np.array([abs(crossing[0]), crossing[2], phase, side*x[3], x[5]])
    return x, phase, side, features / FEATURE_SCALE


def frame(pose, phase, side):
    blend = phase % 1.
    n = (1. - blend) * pose[0, 3:] + blend * pose[1, 3:]
    n *= np.sign(n[1])
    n /= np.linalg.norm(n)
    width = np.cross(n, UP)
    width /= np.linalg.norm(width)
    return side * width, np.cross(width, n)


def effect(poses, x, phase, lateral, vertical):
    """Signed offsets, normal closing speed, and pitch at a common public clock."""
    blend = phase % 1.
    time = phase / 60.
    centers, normals = poses[..., :3], poses[..., 3:].copy()
    normals *= np.where(normals[..., 1:2] >= 0., 1., -1.)
    normal = (1. - blend) * normals[..., 0, :] + blend * normals[..., 1, :]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    center = (1. - blend) * centers[..., 0, :] + blend * centers[..., 1, :]
    offset = x[:3] + x[3:] * time + .5 * GRAVITY * time**2 - center
    center_speed = 60. * (centers[..., 1, :] - centers[..., 0, :])
    normal_speed = 60. * (normals[..., 1, :] - normals[..., 0, :])
    velocity = x[3:] + GRAVITY * time
    closing = np.sum((center_speed - velocity) * normal - normal_speed * offset, axis=-1)
    pitch = np.arcsin(np.clip(normal[..., 2], -1., 1.))
    return np.stack([offset @ lateral, offset @ vertical, closing, pitch], axis=-1)


def drive(observations, controls, gain, stop=None):
    """Translate the public command history into the shared TT655 feedback convention."""
    values = np.zeros((10, 5))
    end = min(10, len(observations)-1, len(controls))
    for i in range(end):
        prev, now = observations[i:i+2]
        body = feedback.body(now['q'], prev['q'], now['ref'])
        values[i] = np.asarray(controls[i])[:5] + gain @ body
        if stop is not None and i >= stop:
            values[i] = 0.
    return values


def incoming_until(observations, tick):
    return len(observations) > tick and all(
        row['x'] is not None and row['x'][4] < -.85
        for row in observations[CUT:tick+1]
    )


def training(gain, mapper, lessons):
    keys, effects, joints, ledger = [], [], [], []
    for path in lessons:
        demonstration = read(path)
        case = demonstration['case']
        pt = point(case['origin'], case['point'])
        w = pt['windows'][case['leg']]
        assert demonstration['history'][:15] == w['pre'] + w['ticks'][:1]
        row = dict(file=path, paid=case['paid'], taught=demonstration['replay']['legal'])
        ledger.append(row)
        sample = public_sample(w)
        if sample is None:
            row['status'] = 'no public crossing in range'
            continue
        if not row['paid'] and not row['taught']:
            row['status'] = 'both failed'
            continue
        x, phase, side, key = sample
        tick = CUT + int(phase)
        own, teacher = w['ticks'], demonstration['history'][14:]
        if not incoming_until(own, tick+1) or not incoming_until(teacher, tick+1):
            row['status'] = 'crossing without two common incoming samples'
            continue
        own_poses, taught_poses = [
            mapper.predict([q['q'] for q in observations[tick:tick+2]])
            for observations in (own, teacher)
        ]
        lateral, vertical = frame(own_poses, phase, side)
        change = effect(taught_poses, x, phase, lateral, vertical)
        change -= effect(own_poses, x, phase, lateral, vertical)
        t = w['t'] + CUT
        old_drive = drive(own[CUT-1:], pt['actions'][t:t+10], gain, stop=tick-CUT+1)
        new_drive = drive(teacher[CUT-1:], demonstration['tape'][CUT:], gain, stop=tick-CUT+1)
        if row['paid']:
            change.fill(0.)
            new_drive = old_drive
        keys.append(key)
        effects.append(np.clip(change/SCALE, -1.5, 1.5))
        joints.append(np.clip(new_drive-old_drive, -.40, .40))
        row.update(status='zero anchor' if row['paid'] else 'rescue', effect=change.tolist())
    return np.array(keys), np.array(effects), np.array(joints), ledger


def effects_to_joints(mapper, impulse, q, prev, sample, target):
    """Allocate one requested task-space change to this body's joint correction."""
    x, phase, side, _ = sample
    i = int(phase)
    clocks = np.array([i, i+1])
    pose_joints = q[:5] + np.minimum(clocks[:, None], 5) * (q[:5] - prev[:5])
    lateral, vertical = frame(mapper.predict(pose_joints), phase, side)

    # The direction of the actuator-to-paddle derivative is destination-specific.
    dq = .001 * impulse[clocks].transpose(2, 0, 1)
    pos = mapper.predict((pose_joints + dq).reshape(-1, 5)).reshape(50, 2, 6)
    neg = mapper.predict((pose_joints - dq).reshape(-1, 5)).reshape(50, 2, 6)
    j = ((effect(pos, x, phase, lateral, vertical) - effect(neg, x, phase, lateral, vertical))
         / (.002 * SCALE)).T
    return allocation.bounded(.03 * j, .03 * target).reshape(10, 5)


def design():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    ROOT.mkdir(exist_ok=True)
    artifacts = Path('artifacts')
    pool = sorted((artifacts / 'tt820_mixed_coach').glob('example-*.json.gz'))
    pool += sorted((artifacts / 'tt875_wide_faults').glob('example-*.json.gz'))
    train = [str(f) for f in pool if read(str(f))['case']['projected'] < -.30]
    left = sorted((artifacts / 'tt877_growing_skill').glob('prior-*.json.gz'))
    right = sorted((artifacts / 'tt874_right_transfer').glob('trio-*.json.gz'))
    cases = []
    for side, files in ((-1, left), (1, right)):
        for path in files:
            pt = point(str(path))
            for leg, w in enumerate(pt['windows']):
                if side * cue(w) > .30:
                    cases.append(dict(file=str(path), leg=leg, wing=side))
    assert len(pool) == 23 and len(left) == len(right) == 12 and len(cases) == 57
    lead_modules = (optical, archive, experience, feedback, drive_model, rollout, practice, allocation)
    files = [Path(m.__file__) for m in lead_modules] + [
        Path(__file__), optical.MAP, rollout.CPP, RESPONSE, drive_model.MODEL,
        experience.T.fast.teacher.PLAN, drive_model.D.prior.CAL,
        *pool, *left, *right, *(Path(read(f)['case']['origin']) for f in train),
    ]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        train=train, cases=cases, roles=ROLES, cap=CAP,
        method='Train left only on physically matched TT820 and TT875 pairs. '
        'Learn teacher-minus-incumbent effects by public encoder history in a '
        'paddle-face frame with lateral axis outward on either wing. Common phase '
        'is optical +10 at projected y=-1.50, within 1 to 9 future ticks. '
        'The later public samples must still show incoming motion on both branches. '
        'Use legal rescues and zero anchors on previously legal strokes. '
        'Read the kernel-weighted effect from current public optical context, with '
        'a zero prior and a three-scale support cutoff. Apply destination-specific '
        'TT395/TT750 derivatives at a causal encoder-rate projection and one bounded '
        'TT752 solve. Compare the same model over unmirrored joint-drive residuals '
        'and the opposite effect. Replay original commands only as a shared offline '
        'anchor, using recorded public body states to reconstruct that drive. '
        'No later body, motion, or award enters either learned test-time residual. '
        'Score all TT878 left and TT874 trio right cues in TT639/TT656 rehearsal, '
        'with no effect on invalid public phase or absent support. No native play.',
        gate='Require nominal incumbent agreement >=85% on each wing and >=75% '
        'balanced accuracy pooled, at least four nominal rescues on actual '
        'native faults, one on right, at most one nominal loss of a native '
        'paid stroke, no lost paid opening, and more nominal legal returns '
        'than either comparison response. Require at least six valid training '
        'rescues and 100 CPU seconds or less total grading. No retuning.'))


def score_case(grader, case, model):
    keys, effects, joints, mapper, impulse, gain, stride = model
    pt = point(case['file'])
    leg = case['leg']
    w = pt['windows'][leg]
    t = w['t'] + CUT
    observations = w['pre'] + w['ticks'][:CUT+1]
    a, b = observations[-2:]
    q, prev, ref = np.array(b['q']), np.array(a['q']), np.array(b['ref'])
    d = drive(w['ticks'][CUT-1:], pt['actions'][t:t+10], gain)
    sample = public_sample(w)
    delta, residual = np.zeros_like(d), np.zeros_like(d)
    target = np.zeros(4)
    support = 0.
    if sample is not None and len(keys):
        distance = np.linalg.norm(keys - sample[3], axis=1)
        weights = np.exp(-.5 * distance**2) * (distance <= 3.)
        support = float(weights.sum())
        weights /= 1. + support
        target = weights @ effects
        delta = effects_to_joints(mapper, impulse, q, prev, sample, target)
        residual = np.einsum('i,ijk->jk', weights, joints)
    archive.load_state(grader, observations, 24)
    grades = practice.grade(grader, np.stack([d, d+residual, d+delta, d-delta]),
                            gain, q, prev, ref, stride)
    return dict(case, native=pt['credit'][leg]['legal'], first=leg == 0,
                support=support, sample=sample is not None, target=target.tolist(),
                correction_rms=float(np.sqrt(np.mean(delta**2))),
                grades=grades.tolist())


def summarize(rows):
    actual = np.array([r['native'] for r in rows], dtype=bool)
    first = np.array([r['first'] for r in rows], dtype=bool)
    legal = np.array([r['grades'] for r in rows])[:, :, 1].astype(bool)
    old = legal[:, 0]
    rescue = ~old[:, None] & legal & ~actual[:, None]
    loss = old[:, None] & ~legal & actual[:, None]
    hit = float(old[actual].mean())
    miss = float((~old[~actual]).mean())
    return dict(n=len(rows), native=int(actual.sum()), agree=int((actual == old).sum()),
                balanced=.5 * (hit+miss), native_win_recall=hit, native_fault_recall=miss,
                legal=legal.sum(axis=0).tolist(), rescues=rescue.sum(axis=0).tolist(),
                losses=loss.sum(axis=0).tolist(), opening_losses=loss[first].sum(axis=0).tolist(),
                eligible=sum(r['sample'] for r in rows))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k)) == v for k, v in p['pins'].items())
    mapper = optical.BodyMap()
    with np.load(drive_model.MODEL) as f:
        gain = f['gain']
    with np.load(RESPONSE) as f:
        impulse = f['response']
    stride = drive_model.D.prior.limits()[0]
    keys, effects, joints, ledger = training(gain, mapper, p['train'])
    model = keys, effects, joints, mapper, impulse, gain, stride
    rollout.compiled()
    rows = []
    start = process_time()
    with experience.grade_environment() as grader:
        for case in p['cases']:
            if process_time() - start >= CAP:
                break
            rows.append(score_case(grader, case, model))
    cpu = process_time() - start
    fully_scored = len(rows) == len(p['cases'])
    n_rescues = sum(r['status'] == 'rescue' for r in ledger)
    results = {}
    advance = False
    if fully_scored:
        pooled = summarize(rows)
        left = summarize([r for r in rows if r['wing'] < 0])
        right = summarize([r for r in rows if r['wing'] > 0])
        results = dict(pooled=pooled, left=left, right=right)
        advance = (cpu <= CAP and n_rescues >= 6 and pooled['balanced'] >= .75
                   and all(s['agree']/s['n'] >= .85 for s in (left, right))
                   and pooled['rescues'][2] >= 4 and right['rescues'][2] >= 1
                   and pooled['losses'][2] <= 1 and pooled['opening_losses'][2] == 0
                   and pooled['legal'][2] > max(pooled['legal'][1], pooled['legal'][3]))
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), cpu=cpu, fully_scored=fully_scored,
        training_rescues=n_rescues, training=ledger, results=results, advance=advance, rows=rows))
    print(dict(cpu=round(cpu, 2), training_rescues=n_rescues, results=results, advance=advance))


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()
