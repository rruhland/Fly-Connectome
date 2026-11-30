"""Archive-only public paddle information at the earned preparation deadline.

No game, render, opponent state, goal, reward or far contact label trains a
readout. Native contact timestamps enter a separate lead-time audit afterward.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from .tt4_transfer_trial import _hash, _read, _write
from .tt50_far_readout import appearance, descriptor
from .tt29_fast_camera import native_ball_pixels
from .tt57_visual_intent import EYES, ROT, FOCAL, OFFSETS

ROOT = Path('artifacts/tt237_early_choice')
PLAN = ROOT/'protocol.json'
RAW = Path('artifacts/tt50_opponent_vision/observations')
DONOR = Path('artifacts/tt228_stock_depth_teacher/camera-lesson.json.gz')
CAMERA = Path('artifacts/tt57_visual_intent/camera-calibration.json')


def freeze():
    files = [Path(__file__), DONOR, CAMERA,
             Path('scripts/experimental/tt50_far_readout.py'),
             Path('scripts/experimental/tt29_fast_camera.py'),
             *sorted(RAW.glob('case-*.npz'))]
    if len(list(RAW.glob('case-*.npz'))) != 24:
        raise ValueError('Need exact historical24×6 RGB archive')
    spec = dict(schema='tt237_deadline_public_information_v1',
        sources={str(p): _hash(p) for p in files},
        deadline='Exact causal TT228 rule: raw stereo outgoing ball crosses y=+.64 with speed>1m/s and <=6control gap; interpolate crossing phase, add the acquired teacher startup_delay_ticks, round to control. Use latest scheduled30Hz image no older than1control. No native far contact timestamp sets or selects the deadline.',
        data='Same historical TT50 first16 complete releases train, last8 hold, all six physical continuous aim forks retained. This is a new decision criterion on previously inspected held trajectories, not unopened independent evidence. All groups/IDs partition only. No goal/seed/private far state/contact label/reward enters features or labels.',
        readout='One fixed kernel ridge(.22): median/IQR training normalization clipped±5; existing additive/interaction ball+paddle RBF. Outgoing-only comparator uses its matching ball kernel. Full visible interaction is existing90D current outgoing ball state plus current/first-to-last/mean28D two-eye silhouettes over four past frames. No feature/model/threshold selection. Cyclic within-release mismatch moves only the visible-paddle block, preserving the actual outgoing state.',
        target='Later public incoming6D ball observation interpolated at y=-1.10; project190mm to y=-1.29 with the prior sensor_future gravity/.98vy convention. Predict [x,z,vx,vy,vz] and compatibility with donor later-public arrival: abs(dx)<=.14m,abs(dz)<=.075m,abs(dvy)<=1.2m/s, the frozen motor registrar support widths. This is a trajectory-compatibility proxy, NOT a label that preparing beats ordinary control.',
        decision='Fixed conservative investment if fitted compatibility>=.75. Also report forced top quarter as a rank diagnostic only. Main qualification requires >=36 common held forks across>=6 releases, >=8 compatible and>=8 incompatible; full normalized lane/height error<=.85×both outgoing-only and mismatched; full captures>=4 compatible with precision>=.8 and<=2 incompatible, >=2 more compatible captures than EACH comparator at no more incompatible choices; >=80% selected cases meet210ms pre-far-contact in posthoc timing audit. No native test unless this survives AND independent TT235 shows an actual preparation/ordinary decision trade.',
        bounds='Archive only. No native physics steps, camera renders, motor commands, new rollout or online learner update. Missing inputs and unavailable deadlines count; no later gate substitution.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != spec:
        raise ValueError('Do not alter sealed TT237 protocol')
    _write(PLAN, spec)
    print('sealed', _hash(PLAN))


def stereo(frame):
    rays = []
    for i, rgb in enumerate(frame):
        sight = native_ball_pixels(rgb)
        if sight is None:
            return None
        pixel = sight.center+OFFSETS[i]
        r = np.r_[(pixel-[191.5, 143.5])/FOCAL, 1.]@ROT[i]
        rays.append(r/np.linalg.norm(r))
    A = [np.eye(3)-np.outer(r, r) for r in rays]
    return np.linalg.lstsq(sum(A), sum(a@e for a, e in zip(A, EYES)), rcond=None)[0]


def arrival(y):
    # The same fixed public extrapolation convention as TT51, for190mm.
    y = np.asarray(y)
    x, z, vx, vy, vz = y.T
    dt = .19/np.maximum(1.35, -.98*vy)
    return np.array([x+dt*vx, z+dt*vz-4.905*dt*dt,
                     vx, vy, vz-9.81*dt]).T


def donor():
    doc = _read(DONOR)
    old = None
    target = None
    for r in doc['capture']['public_rows']:
        if r['pv'] is None or r['pv'][4] >= -.9:
            continue
        x = np.asarray(r['pv'])
        if old is not None and old[1] > -1.10 >= x[1]:
            state = old+(x-old)*((-1.10-old[1])/(x[1]-old[1]))
            target = arrival(state[[0, 2, 3, 4, 5]])
            break
        old = x
    if target is None:
        raise ValueError('No later-public donor arrival')
    return float(doc['ledger']['startup_delay_ticks']), target


def compatible(y, reference):
    return np.max(abs(np.asarray(y)[..., [0, 1, 3]]-reference[[0, 1, 3]])/
                  np.array([.14, .075, 1.2]), axis=-1) <= 1.


def extract(delay, reference):
    paths = sorted(RAW.glob('case-*.npz'))
    # Background is fitted exclusively on the16 training releases.
    calibration = []
    for p in paths[:16]:
        with np.load(p) as z:
            calibration.extend(z['rgb'][np.linspace(0, len(z['rgb'])-1, 16, dtype=int)])
    background = np.median(calibration, axis=0).astype(np.uint8)
    rows, absent = [], []
    for file_index, p in enumerate(paths):
        with np.load(p) as z:
            raw = {k: z[k] for k in z.files}
        # 'contact' is deliberately excluded here; timing audit loads it later.
        for stream in range(len(raw['label'])):
            ix = np.flatnonzero(raw['stream'] == stream)
            previous = None
            cue = None
            target_tick = None
            history = []
            found = None
            for k in ix:
                tick = int(raw['tick'][k])
                point = stereo(raw['rgb'][k])
                history.append(appearance(raw['rgb'][k], background))
                if point is not None and np.isfinite(point).all() and -1.96 < point[1] < 1.98 and .52 < point[2] < 1.68:
                    if previous is not None and cue is None:
                        j, old = previous
                        speed = (point[1]-old[1])/max(1.e-8, (tick-j)/60)
                        if old[1] < .64 <= point[1] and speed > 1. and tick-j <= 6:
                            phase = j+(tick-j)*(.64-old[1])/(point[1]-old[1])
                            cue = dict(at=tick, phase=float(phase))
                            target_tick = max(tick, int(round(phase+delay)))
                    previous = tick, point.copy()
                if cue is not None and tick <= target_tick < tick+2:
                    x = raw['ball'][k]
                    f = descriptor(history, x) if np.isfinite(x).all() and x[4] > .9 else None
                    if f is not None:
                        found = dict(file_index=file_index, release=int(raw['id']), stream=stream,
                            held=file_index >= 16, cue=cue, decision_tick=target_tick, image_tick=tick,
                            feature=f.tolist())
                    break
            label = raw['label'][stream]
            if found is None or not np.isfinite(label).all():
                absent.append(dict(file_index=file_index, release=int(raw['id']), stream=stream,
                    held=file_index >= 16, cue=cue, decision_tick=target_tick,
                    reason='no timely supported descriptor' if found is None else 'no later public label'))
                continue
            y = arrival(label[[0, 2, 3, 4, 5]])
            found.update(target=y.tolist(), compatible=bool(compatible(y, reference)))
            rows.append(found)
        print('extracted', file_index, 'rows', len(rows), 'missing', len(absent), flush=True)
    return rows, absent


class Kernel:
    def __init__(self, x, y, full):
        self.full = full
        self.mean = np.median(x, axis=0)
        self.scale = np.maximum(np.percentile(abs(x-self.mean), 75, axis=0), .001)
        self.x = self.normal(x)
        self.bias = y.mean(axis=0)
        self.weights = solve(self.gram(self.x, self.x)+.22*np.eye(len(x)),
                             y-self.bias, assume_a='pos')

    def normal(self, x):
        return np.clip((x-self.mean)/self.scale, -5, 5)

    def gram(self, a, b):
        ball = cdist(a[:, :6], b[:, :6], 'sqeuclidean')/6
        if not self.full:
            return .35*np.exp(-ball/.95)+.30+.35*np.exp(-ball/2.8)
        shape = cdist(a[:, 6:], b[:, 6:], 'sqeuclidean')/(a.shape[1]-6)
        return (.35*np.exp(-ball/.95)+.30*np.exp(-shape/1.3)
                +.35*np.exp(-ball/2.8-shape/2.2))

    def predict(self, x):
        return self.gram(self.normal(x), self.x)@self.weights+self.bias


def timing(rows):
    # Posthoc audit only: contact times never align/select model observations.
    contacts = {}
    for file_index in {r['file_index'] for r in rows}:
        with np.load(RAW/f'case-{file_index:02d}.npz') as z:
            contacts[file_index] = z['contact'].copy()
    return np.array([(contacts[r['file_index']][r['stream']]-r['decision_tick'])/60 for r in rows])


def metrics(pred, target, truth, leads, releases):
    choice = pred[:, -1] >= .75
    error = abs(pred[:, :5]-target)
    rank = np.argsort(-pred[:, -1])[:int(np.ceil(len(pred)/4))]
    return dict(n=len(pred), compatible=int(truth.sum()),
        mae=error.mean(axis=0).tolist(),
        lane_height_normalized_mae=float(np.mean(error[:, :2]/[.14, .075])),
        compatibility_brier=float(np.mean((np.clip(pred[:, -1], 0, 1)-truth)**2)),
        investments=int(choice.sum()), captured=int(sum(choice & truth)),
        false_investments=int(sum(choice & ~truth)),
        precision=float(np.mean(truth[choice])) if choice.any() else None,
        selected_timely_fraction=float(np.mean(leads[choice] >= .210)) if choice.any() else None,
        timely_captured=int(sum(choice & truth & (leads >= .210))),
        top_quarter_captured=int(sum(truth[rank])),
        per_release=[dict(release=int(g), n=int(sum(releases == g)),
            lane_height_normalized_mae=float(np.mean(error[releases == g, :2]/[.14, .075])))
            for g in np.unique(releases)])


def run():
    spec = _read(PLAN)
    if any(_hash(Path(p)) != h for p, h in spec['sources'].items()):
        raise ValueError('Changed fixed TT237 inputs')
    clock, cpu = monotonic(), process_time()
    delay, reference = donor()
    rows, absent = extract(delay, reference)
    X = np.array([r['feature'] for r in rows])
    Y = np.array([r['target']+[float(r['compatible'])] for r in rows])
    held = np.array([r['held'] for r in rows])
    releases = np.array([r['release'] for r in rows])
    if set(releases[held]) & set(releases[~held]):
        raise ValueError('Release partition overlaps')
    models = dict(outgoing_only=Kernel(X[~held, :6], Y[~held], False),
                  visible_interaction=Kernel(X[~held], Y[~held], True))
    shifted = X[held].copy()
    for g in np.unique(releases[held]):
        select = releases[held] == g
        shifted[select, 6:] = np.roll(shifted[select, 6:], 1, axis=0)
    pred = dict(outgoing_only=models['outgoing_only'].predict(X[held, :6]),
                visible_interaction=models['visible_interaction'].predict(X[held]),
                mismatched_interaction=models['visible_interaction'].predict(shifted))
    selected = [r for r in rows if r['held']]
    lead = timing(selected)
    truth = Y[held, -1].astype(bool)
    results = {k: metrics(p, Y[held, :5], truth, lead, releases[held]) for k, p in pred.items()}
    own, full, wrong = (results[k] for k in ('outgoing_only', 'visible_interaction', 'mismatched_interaction'))
    support = len(truth) >= 36 and len(set(releases[held])) >= 6 and min(sum(truth), sum(~truth)) >= 8
    gained = all(full['lane_height_normalized_mae'] <= .85*z['lane_height_normalized_mae']
                 and full['captured'] >= z['captured']+2
                 and full['false_investments'] <= z['false_investments'] for z in (own, wrong))
    policy = (full['captured'] >= 4 and full['precision'] is not None and full['precision'] >= .8
              and full['false_investments'] <= 2 and full['selected_timely_fraction'] >= .8)
    report = dict(schema='tt237_deadline_public_information_v1', protocol_sha256=_hash(PLAN),
        donor_public_arrival=reference.tolist(), startup_delay_controls=delay,
        training_rows=int(sum(~held)), held_rows=int(sum(held)), absent=absent,
        train_releases=sorted(set(releases[~held].tolist())), held_releases=sorted(set(releases[held].tolist())),
        lead_before_far_s=np.percentile(lead, [0, 10, 50, 90, 100]).tolist(),
        held_meeting210ms=int(sum(lead >= .210)), results=results,
        gate=dict(support=bool(support), gained=bool(gained), decision=bool(policy), passed=bool(support and gained and policy)),
        status='archive_gate_pass_requires_independent_motor_trade' if support and gained and policy else 'archive_gate_failed_no_native_selection',
        limitation='Compatibility with a public demonstrated trajectory is not a causal prepare-versus-ordinary reward. Historical held trajectories were inspected in earlier studies. Native far timing is grading only and is unavailable to an actual selection policy.',
        actual_native_controls=0, actual_new_renders=0, new_motor_choices=0,
        cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-clock)
    _write(ROOT/'summary.json', report)
    _write(ROOT/'measurements.json', dict(rows=rows, absent=absent))
    _write(ROOT/'held-predictions.json', [dict(release=r['release'], stream=r['stream'],
        decision_tick=r['decision_tick'], image_tick=r['image_tick'], lead_before_far_s=float(l),
        target=r['target'], compatible=r['compatible'],
        predictions={k: p[i].tolist() for k, p in pred.items()})
        for i, (r, l) in enumerate(zip(selected, lead, strict=True))])
    print(report['status'], report['gate'], flush=True)
    print({k: {a: b for a, b in v.items() if a != 'per_release'} for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal', 'run'))
    args = parser.parse_args()
    freeze() if args.mode == 'seal' else run()
