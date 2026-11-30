"""One archive-coverage completion, preserving every held decision/input.

The primary raw-crop result stays untouched. The full-view public tracker was
already retained beside each cropped image. It can restore training feed cues
outside the crop; held clocks and features must remain exactly unchanged.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from . import tt237_early_choice as core
from .tt4_transfer_trial import _read, _write, _hash

PLAN = core.ROOT/'completion.protocol.json'


def seal():
    files = [Path(__file__), core.PLAN, core.ROOT/'summary.json',
             core.ROOT/'measurements.json', Path(core.__file__),
             Path('scripts/experimental/tt37_joint_capture.py')]
    spec = dict(schema='tt237_public_track_completion_v1',
        sources={str(p): _hash(p) for p in files},
        amendment='Declared AFTER inspecting primary negative result:9/16 training release crossings are absent from the stored far crop. The archive retains the actual contemporaneous full-view public six-field tracker, which is legal ordinary learner evidence. Restore feed cues from its position fields, retaining the exact same public plane/delay, appearance descriptor, background, split, model, target, threshold and qualification. Before refitting require ALL48 original held image clocks and complete feature vectors to be bitwise unchanged. Otherwise stop; do not replace or tune a held deadline.',
        limitation='A tracker-propagated crossing is a legal alternative public cue, not proof that unretained raw full-image pixels were measured then. No new native acquisition or genuine independent course. This is a bounded coverage check, not a second perception model or threshold search.')
    if PLAN.exists() and _read(PLAN) != spec:
        raise ValueError('Changed fixed completion')
    _write(PLAN, spec)
    print('sealed completion', _hash(PLAN))


def extract(delay, reference):
    paths = sorted(core.RAW.glob('case-*.npz'))
    calibration = []
    for p in paths[:16]:
        with np.load(p) as z:
            calibration.extend(z['rgb'][np.linspace(0, len(z['rgb'])-1, 16, dtype=int)])
    background = np.median(calibration, axis=0).astype(np.uint8)
    rows, absent = [], []
    for file_index, p in enumerate(paths):
        with np.load(p) as z:
            raw = {k: z[k] for k in z.files}
        for stream in range(len(raw['label'])):
            previous = cue = target_tick = found = None
            history = []
            for k in np.flatnonzero(raw['stream'] == stream):
                tick = int(raw['tick'][k])
                x = raw['ball'][k]
                # Sole information-source change: actual full-view public track.
                point = x[:3] if np.isfinite(x).all() else None
                history.append(core.appearance(raw['rgb'][k], background))
                if point is not None and -1.96 < point[1] < 1.98 and .52 < point[2] < 1.68:
                    if previous is not None and cue is None:
                        j, old = previous
                        speed = (point[1]-old[1])/max(1.e-8, (tick-j)/60)
                        if old[1] < .64 <= point[1] and speed > 1. and tick-j <= 6:
                            phase = j+(tick-j)*(.64-old[1])/(point[1]-old[1])
                            cue = dict(at=tick, phase=float(phase))
                            target_tick = max(tick, int(round(phase+delay)))
                    previous = tick, point.copy()
                if cue is not None and tick <= target_tick < tick+2:
                    f = core.descriptor(history, x) if np.isfinite(x).all() and x[4] > .9 else None
                    if f is not None:
                        found = dict(file_index=file_index, release=int(raw['id']), stream=stream,
                            held=file_index >= 16, cue=cue, decision_tick=target_tick,
                            image_tick=tick, feature=f.tolist())
                    break
            label = raw['label'][stream]
            if found is None or not np.isfinite(label).all():
                absent.append(dict(file_index=file_index, release=int(raw['id']), stream=stream,
                    held=file_index >= 16, cue=cue, decision_tick=target_tick))
                continue
            y = core.arrival(label[[0, 2, 3, 4, 5]])
            found.update(target=y.tolist(), compatible=bool(core.compatible(y, reference)))
            rows.append(found)
    return rows, absent


def run():
    spec = _read(PLAN)
    if any(_hash(Path(p)) != h for p, h in spec['sources'].items()):
        raise ValueError('Changed sealed completion inputs')
    clock, cpu = monotonic(), process_time()
    delay, reference = core.donor()
    rows, absent = extract(delay, reference)
    previous = _read(core.ROOT/'measurements.json')['rows']
    old_held = {(r['release'], r['stream']): r for r in previous if r['held']}
    new_held = {(r['release'], r['stream']): r for r in rows if r['held']}
    changes = []
    for key, old in old_held.items():
        new = new_held.get(key)
        if new is None or any(old[k] != new[k] for k in ('decision_tick', 'image_tick', 'feature', 'target')):
            changes.append(key)
    parity = (old_held.keys() == new_held.keys() and not changes)
    report = dict(schema='tt237_public_track_completion_v1', protocol_sha256=_hash(PLAN),
                  held_inputs_exact=parity, held_input_changes=changes,
                  original_training_rows=sum(not r['held'] for r in previous),
                  completed_training_rows=sum(not r['held'] for r in rows),
                  original_held_rows=len(old_held), completed_held_rows=len(new_held),
                  absent=absent, actual_native_controls=0, actual_new_renders=0,
                  new_motor_choices=0)
    if not parity:
        report['status'] = 'held_input_parity_failed_no_refit'
    else:
        X = np.array([r['feature'] for r in rows])
        Y = np.array([r['target']+[float(r['compatible'])] for r in rows])
        held = np.array([r['held'] for r in rows])
        releases = np.array([r['release'] for r in rows])
        if set(releases[held]) & set(releases[~held]):
            raise ValueError('Training/held release overlap')
        ball = core.Kernel(X[~held, :6], Y[~held], False)
        full = core.Kernel(X[~held], Y[~held], True)
        shuffled = X[held].copy()
        for g in np.unique(releases[held]):
            ix = releases[held] == g
            shuffled[ix, 6:] = np.roll(shuffled[ix, 6:], 1, axis=0)
        pred = dict(outgoing_only=ball.predict(X[held, :6]),
                    visible_interaction=full.predict(X[held]),
                    mismatched_interaction=full.predict(shuffled))
        selected = [r for r in rows if r['held']]
        lead = core.timing(selected)
        truth = Y[held, -1].astype(bool)
        results = {k: core.metrics(p, Y[held, :5], truth, lead, releases[held])
                   for k, p in pred.items()}
        own, view, wrong = (results[k] for k in ('outgoing_only', 'visible_interaction', 'mismatched_interaction'))
        support = (len(truth) >= 36 and len(set(releases[held])) >= 6
                   and min(sum(truth), sum(~truth)) >= 8)
        gained = all(view['lane_height_normalized_mae'] <= .85*z['lane_height_normalized_mae']
                     and view['captured'] >= z['captured']+2
                     and view['false_investments'] <= z['false_investments'] for z in (own, wrong))
        policy = (view['captured'] >= 4 and view['precision'] is not None and view['precision'] >= .8
                  and view['false_investments'] <= 2 and view['selected_timely_fraction'] >= .8)
        report.update(results=results, training_releases=sorted(set(releases[~held].tolist())),
            gate=dict(support=bool(support), gained=bool(gained), decision=bool(policy),
                      passed=bool(support and gained and policy)),
            status='archive_gate_pass_requires_independent_motor_trade' if support and gained and policy else 'completed_archive_gate_failed_no_native_selection')
        _write(core.ROOT/'completed-held-predictions.json', [dict(release=r['release'], stream=r['stream'],
            decision_tick=r['decision_tick'], target=r['target'], compatible=r['compatible'],
            lead_before_far_s=float(lead[i]), predictions={k: p[i].tolist() for k, p in pred.items()})
            for i, r in enumerate(selected)])
    report.update(cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-clock)
    _write(core.ROOT/'completion-summary.json', report)
    print(report['status'], 'held exact', parity)
    if 'results' in report:
        print({k: {a: b for a, b in v.items() if a != 'per_release'} for k, v in report['results'].items()})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal', 'run'))
    args = parser.parse_args()
    seal() if args.mode == 'seal' else run()
