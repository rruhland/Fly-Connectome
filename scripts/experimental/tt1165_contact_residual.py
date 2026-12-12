"""Freeze a public arm-to-contact residual and grade it on archived tasks."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from .tt1065_rotary_transfer import Arm, MODEL as ARM_MODEL, basis


ROOT = Path('artifacts/tt1166_contact_residual')
PLAN = ROOT / 'protocol.json'
SOURCE = Path('artifacts/tt905_confirmation/carry-02.json.gz')
TABLE = Path('artifacts/tt817_mixed_practice')
AIM = Path('artifacts/tt1125_face_transfer/wrist')
CENTER = Path('artifacts/tt1135_face_controls/center')
GRAVITY = np.array([0., 0., -9.81])
FACE_HEIGHT = .026
RADIUS = .076
HANDLE_LIMIT = -.04333
CAP = .020
FEATURE_SCALE = .010
RESOLUTION = .005
NAMES = ('geometry', 'constant', 'shuffled', 'learned')


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as file:
        return json.load(file)


def write(path, data):
    with path.open('x') as file:
        json.dump(data, file, indent=2)
        file.write('\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def design():
    table = sorted(TABLE.glob('point-*.json.gz'))
    pairs = [(f, CENTER / f.name) for f in sorted(AIM.glob('*-long-*.json.gz'))
             if not f.name.startswith('audit-')]
    assert len(table) == 12 and len(pairs) == 8
    files = [SOURCE, ARM_MODEL, Path(__file__).resolve().relative_to(Path.cwd()),
             *table, *(f for pair in pairs for f in pair)]
    ROOT.mkdir(exist_ok=True)
    write(PLAN, dict(
        source=str(SOURCE), table=list(map(str, table)),
        pairs=[[str(f) for f in pair] for pair in pairs],
        pins={str(f): digest(f) for f in files},
        decision='Use the first available optical observation that forecasts a face crossing '
                 'three to five controls ahead. Use only available position and velocity, '
                 'current and previous encoders, and current and previous commanded joint '
                 'reference. Extrapolate the paddle once with the frozen TT653 motion fit. '
                 'A bounded affine residual uses local tangential motion over the time to '
                 'encounter, current reference lag, and preceding issued reference change.',
        labels='Fit two fixed-gravity arcs around an observed reversal. Measure their '
               'closest meeting in the paddle coordinates interpolated from encoder '
               'samples. Native events do not locate, select, or train these predictions. '
               'Report any arrivals with no prediction or usable optical label.',
        comparison='Train all fits on TT905 only, evaluate frozen on TT817 and all corrected '
                   'TT1125/TT1135 wrist tapes. Use equal weight per point or drop in each '
                   'cohort. Compare geometry, a constant residual, and a fixed shuffle '
                   'within TT905. Reuse each matched pair only at its first release '
                   'encounter for action ranking. Require a 5 mm optical margin difference '
                   'and an enacted action difference strictly before both decision ticks.',
        gate='Require at least 20 percent less mean absolute signed depth error than geometry '
             'on both TT817 and wrist bouncing, and smaller error than the constant and '
             'shuffle on both. Require at least six correct margin orderings in the eight '
             'matched pairs, and no increase in optical danger classified as safe. If fewer '
             'than six pairs can resolve an action contrast, the paired gate is inconclusive.',
    ))


def poses(arm, q, extra):
    pose = arm.pose(q)
    shaft = basis(q, *arm.sign)[:, :, 9]
    normal = pose[:, 3:]
    pose[:, :3] += extra * shaft
    lateral = np.cross(normal, shaft)
    return pose[:, :3], normal, np.stack((shaft, lateral), axis=1)


def crossing(p, v, centre, velocity, normal):
    if (v - velocity) @ normal > 0:
        normal = -normal
    gap = (p - centre) @ normal - FACE_HEIGHT
    rate = (v - velocity) @ normal
    acceleration = GRAVITY @ normal
    discriminant = rate * rate - 2 * acceleration * gap
    if gap <= 0 or rate >= -.4 or discriminant < 0:
        return None
    return 2 * gap / (-rate + np.sqrt(discriminant))


def guess(arm, optical, q, ref, extra):
    """Find the first causal forecast. The array contains one incoming interval."""
    centre, normal, axes = poses(arm, q, extra)
    for i, x in enumerate(optical):
        if i == 0 or x is None:
            continue
        lag = ref[i, :5] - q[i, :5]
        issued = ref[i, :5] - ref[i - 1, :5]
        jac = arm.tangent(q[i])[:3]
        # Compare holding the current and previous references from the same measured body.
        # The TT653 fit describes differences, so q and backward increment cancel.
        step = issued @ arm.motion[10:15]
        velocity = 60 * (centre[i] - centre[i - 1]) + 30 * (jac @ step)
        p, v = np.asarray(x).reshape(2, 3)
        delay = crossing(p, v, centre[i], velocity, normal[i])
        if delay is None or not 3 <= delay * 60 <= 5:
            continue
        contact = p + delay * v + .5 * delay**2 * GRAVITY
        nominal = axes[i] @ (contact - centre[i] - delay * velocity)
        features = np.stack((axes[i] @ (delay * velocity), axes[i] @ jac @ lag,
                             axes[i] @ jac @ issued), axis=1)
        return i, nominal, features
    return None


def arc(samples, zero):
    time = (np.array([i for i, _ in samples]) - zero) / 60
    p = np.array([x[:3] for _, x in samples]) - .5 * time[:, None]**2 * GRAVITY
    offset, velocity = np.linalg.lstsq(np.c_[np.ones(len(time)), time], p, rcond=None)[0]
    return offset, velocity


def realized(arm, arriving, departing, q, extra):
    """Retrospective optical target. It has no role in choosing the forecast clock."""
    if len(arriving) < 4 or len(departing) < 4:
        return None
    before, after = arriving[-1][0], departing[0][0]
    if not 0 < after - before <= 12:
        return None
    p, v = arc(arriving[-4:], before)
    r, w = arc(departing[:4], before)
    turn = w - v
    if turn @ turn < 1.:
        return None
    delay = -(r - p) @ turn / (turn @ turn)
    tick = before + 60 * delay
    if not max(0, before - 1) <= tick <= min(after + 1, len(q) - 1):
        return None
    if np.linalg.norm(r - p + delay * turn) > .020:
        return None
    lo = int(tick)
    fraction = tick - lo
    joint = q[lo] + fraction * (q[min(lo + 1, len(q) - 1)] - q[lo])
    centre, _, axes = poses(arm, joint[None], extra)
    contact = .5 * (p + r + delay * (v + w)) + .5 * delay**2 * GRAVITY
    return tick, axes[0] @ (contact - centre[0])


def assess(arm, optical, q, ref, arriving, departing, extra, known):
    candidate = guess(arm, optical, q[:len(optical)], ref[:len(optical)], extra)
    target = realized(arm, arriving, departing, q, extra)
    if target is None or candidate is None or candidate[0] >= target[0]:
        return None
    anchor, nominal, features = candidate
    return dict(tick=anchor, hit=target[0], nominal=nominal, features=features,
                target=target[1], known=known)


def table_rows(arm, point):
    out = []
    for w in point['windows']:
        optics = [s['x'] for s in w['ticks']]
        q = np.array([s['q'] for s in w['ticks']])
        ref = np.array([s['ref'] for s in w['ticks']])
        arriving = [(i, x) for i, x in enumerate(optics) if x is not None and x[4] < -.8]
        departing = [(i - w['t'], x) for i, x in w.get('outgoing', []) if x[4] > .8]
        out.append(assess(arm, optics, q, ref, arriving, departing, 0., w['t']))
    return out


def bounce_rows(arm, record):
    optics, q, ref = zip(*record['history'])
    q, ref = np.asarray(q), np.asarray(ref)
    rows = []
    start = 0
    for tick, x in enumerate(optics):
        if x is None or x[5] < .4:
            continue
        arriving = [(i - start, optics[i]) for i in range(max(start, tick - 8), tick)
                    if optics[i] is not None and optics[i][5] < -.4]
        if not arriving:
            continue
        departing = [(i - start, optics[i]) for i in range(tick, min(tick + 6, len(optics)))
                     if optics[i] is not None and optics[i][5] > .4]
        rows.append(assess(arm, optics[start:tick], q[start:], ref[start:],
                           arriving, departing, .006, start))
        start = tick
    return rows


def fit(rows):
    features = np.stack([r['features'] for r in rows]) / FEATURE_SCALE
    residual = np.stack([r['target'] - r['nominal'] for r in rows])
    constant = np.median(residual, axis=0)
    shuffle = np.random.default_rng(1165).permutation(len(rows))
    models = []
    for assignment in (shuffle, np.arange(len(rows))):
        model = []
        for inputs, labels, intercept in zip(features.transpose(1, 0, 2),
                                             residual.T, constant, strict=True):
            gram = inputs.T @ inputs + 8 * np.eye(inputs.shape[-1])
            model.append(np.linalg.solve(gram, inputs.T @ (labels[assignment] - intercept)))
        models.append(np.array(model))
    support = np.percentile(features, [.5, 99.5], axis=0)
    return constant, np.array(models), support


def predictions(row, fitted):
    constant, models, support = fitted
    x = row['features'] / FEATURE_SCALE
    in_support = np.all((support[0] <= x) & (x <= support[1]), axis=1)
    conditional = np.sum(models * x, axis=2) + constant
    adjustment = np.vstack((np.zeros(2), constant, np.where(in_support, conditional, 0.)))
    return row['nominal'] + np.clip(adjustment, -CAP, CAP), in_support


def clearance(patch):
    return np.minimum(RADIUS - np.linalg.norm(patch, axis=-1), patch[..., 0] - HANDLE_LIMIT)


def metrics(groups, fitted):
    counts, errors, coverage, unsafe = [], [], [], []
    for group in groups:
        rows = [r for r in group if r is not None]
        counts.append([len(group), len(rows)])
        if not rows:
            continue
        joints, supported = zip(*(predictions(r, fitted) for r in rows))
        prediction = np.stack(joints)
        target = np.stack([r['target'] for r in rows])
        errors.append(1000 * np.mean(abs(prediction - target[:, None]), axis=0))
        unsafe.append(((clearance(target)[:, None] < 0) & (clearance(prediction) >= 0)).sum(axis=0))
        coverage.append(np.sum(supported, axis=0))
    return dict(counts=counts, depth_lateral_mae_mm=np.mean(errors, axis=0).tolist(),
                supported=np.sum(coverage, axis=0).tolist(), unsafe_as_safe=np.sum(unsafe, axis=0).tolist())


def assess_pairs(pairs, fitted):
    results = []
    for name, a, b, rows_a, rows_b in pairs:
        ta, tb = a['trial'], b['trial']
        assert ta['seed'] == tb['seed'] and ta['physics'] == tb['physics']
        early = next((i for i, (u, v) in enumerate(zip(ta['actions'], tb['actions'])) if u != v), None)
        row = dict(file=name, early_command_difference=early, archived_scores=[ta['score'], tb['score']])
        x, y = rows_a[0] if rows_a else None, rows_b[0] if rows_b else None
        if x is None or y is None:
            results.append(dict(row, eligible=False, reason='Missing optical forecast or target'))
            continue
        anchors = [z['known'] + z['tick'] for z in (x, y)]
        margin = float(clearance(x['target']) - clearance(y['target']))
        comparison = clearance(predictions(x, fitted)[0]) - clearance(predictions(y, fitted)[0])
        eligible = early is not None and early < min(anchors) and abs(margin) >= RESOLUTION
        results.append(dict(row, eligible=eligible, anchors=anchors, optical_margin_delta_mm=1000 * margin,
                            prediction_delta_mm=(1000 * comparison).tolist(),
                            correct=(comparison * margin > 0).tolist()))
    eligible = [r['correct'] for r in results if r['eligible']]
    return dict(rows=results, eligible=len(eligible),
                correct=np.asarray(eligible).sum(axis=0).tolist() if eligible else [0] * len(NAMES))


def run():
    start = process_time()
    p = read(PLAN)
    assert all(digest(Path(f)) == claimed for f, claimed in p['pins'].items())
    arm = Arm()
    source = [table_rows(arm, point) for point in read(Path(p['source']))['points']]
    fitted = fit([r for group in source for r in group if r is not None])
    table = [table_rows(arm, read(Path(f))['point']) for f in p['table']]
    pairs = []
    for a, b in p['pairs']:
        x, y = read(Path(a)), read(Path(b))
        pairs.append((Path(a).name, x, y, bounce_rows(arm, x), bounce_rows(arm, y)))
    bounce = [rows for *_, a, b in pairs for rows in (a, b)]
    scores = dict(source=metrics(source, fitted), table=metrics(table, fitted),
                  bounce=metrics(bounce, fitted))
    paired = assess_pairs(pairs, fitted)
    status = {}
    for cohort in ('table', 'bounce'):
        score = scores[cohort]
        baseline, constant, shuffled, learned = np.array(score['depth_lateral_mae_mm'])[:, 0]
        status[cohort] = bool(learned <= .8 * baseline and learned < min(constant, shuffled) and
                              score['unsafe_as_safe'][-1] <= score['unsafe_as_safe'][0])
    status['paired'] = ('inconclusive' if paired['eligible'] < 6 else
                        'pass' if paired['correct'][-1] >= 6 else 'fail')
    write(ROOT / 'summary.json', dict(protocol=digest(PLAN), columns=NAMES, scores=scores,
                                     paired=paired, status=status,
                                     fitted=[x.tolist() for x in fitted], cpu=process_time() - start))
    for scope, score in scores.items():
        print(scope, np.sum(score['counts'], axis=0).tolist(), score['depth_lateral_mae_mm'])
    print(status, process_time() - start)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('design', 'run'))
    globals()[parser.parse_args().command]()
