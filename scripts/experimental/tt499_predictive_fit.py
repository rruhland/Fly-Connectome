"""Fixed release-excluded predictive-state capacity test; no new game course."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time
import os

import numpy as np
from scipy.spatial import cKDTree

from . import tt499_predictive_state as actor
from . import tt487_teacher_residual as original
from .tt4_transfer_trial import _hash, _read, _write

ROOT = actor.ROOT
PLAN = ROOT/'protocol.json'
FOLDS = ((0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11))
MODES = ('future_commands', 'commands_and_encoders')


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(parents=True, exist_ok=True)
    source = _read(original.PLAN)
    files = [Path(f) for f in source['demos']]
    pins = [*files, original.PLAN, original.ROOT/'residual.npz', original.ROOT/'training.json',
            Path(actor.__file__), Path(__file__)]
    p = dict(schema='tt499_continuous_predictive_state_capacity_v1',
        pins={str(f): _hash(f) for f in pins}, teacher_files=list(map(str, files)),
        folds=FOLDS, rank=actor.RANK, observation_features=actor.OBS_WIDTH,
        action_features=actor.ACTION_WIDTH, ridge=actor.RIDGE,
        maximum_recurrent_operator_norm=actor.MAX_STATE_NORM,
        modes=MODES, future_controls=5, attained_controls=[2, 5],
        input='Current original27D public key plus the actual previously issued5D command; only learned continuous state persists. No future, plan, stroke ID or native state in actor.',
        fit='Predict future5 executed commands and optionally measured encoder displacement/velocity at2/5 controls from causal past. Reduced rank12, then stable observer regression. Fit current signed correction to the exact learned base from causally replayed states, not true future states. Fixed random features/linear least-squares only.',
        offline_limit='Teacher sensor/encoder trajectories remain teacher-forced; recurrence is free of future-state initialization. This is a capacity gate, never an autonomous game result.',
        diagnostic='Same four release-excluded groups as TT496. Compare all three policies on identical paid-final8 and whole-inward sampled clocks (max384 of each per held release). Native contact annotations only define diagnostic masks, not training/features.',
        gate=dict(required_late_strong_direction_error_reduction=.15,
            no_worse_whole_inward_rms=True, maximum_actor_cpu_ms_per_control=1.,
            decision='At least one fixed recurrent mode must pass all criteria vs the same-fold TT487. Prefer encoder mode only if it passes and has lower late wrong-direction count; otherwise commands-only if it passes. No rank/width/gain/regularization sweep. If neither passes, stop without new games.'),
        native_conditional='Only after gate: four preassigned complete known-source TT478 points vs initialTT487 with actual previous pupil control driving the observer. Require more legal and powered returns without extra zeros before proposing a new full-streak assessment. Same initial feed preserved until actual first public inward cue.',
        core=0, niceness=5)
    _write(PLAN, p)
    return p


def check():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f, h in p['pins'].items()):
        raise ValueError('Frozen predictive-state diagnostic source changed')
    return p


def geometry():
    # Static installed actuator convention only. No ball/native dynamics or
    # live plant state is a fitted observation or target.
    original.source.motor.worker([0])
    _, _, stride, lo, hi = original.source.motor.WORLD[0][1]
    return tuple(np.asarray(v).copy() for v in (stride, lo, hi))


def tapes(p, stride, lo, hi):
    with np.load(original.ROOT/'residual.npz') as z:
        keys = z['keys'].astype(float)
        residuals = z['targets'].astype(float)
    counts = [r['clocks'] for r in _read(original.ROOT/'training.json')['rows']]
    if len(keys) != sum(counts):raise ValueError('Teacher key alignment changed')
    cursor, result = 0, []
    for fn, n in zip(p['teacher_files'], counts, strict=True):
        record = _read(Path(fn));d = record['record'];public = d['public_demonstration']
        if len(public) != n or [r['t'] for r in public] != list(range(n)):
            raise ValueError('Missing actual public control')
        if [r['u'] for r in public] != d['actions']:raise ValueError('Unissued action in supervision')
        u = np.array([r['u'][:5] for r in public])
        q = np.array([r['q'][:5] for r in public])
        ref = np.array([r['ref'][:5] for r in public])
        base = np.array([r['base_ref'][:5] for r in public])
        base_u = np.clip((np.clip(base, lo, hi)-ref)/stride, -.8, .8)
        low_u = np.maximum(-.8, (lo-ref)/stride)
        high_u = np.minimum(.8, (hi-ref)/stride)
        velocity = np.vstack((np.zeros((1, 5)), np.diff(q, axis=0)/actor.DT))
        valid = n-actor.HORIZON
        future = np.column_stack([u[j:j+valid] for j in range(5)] +
            [(q[j:j+valid]-q[:valid])/.15 for j in (2, 5)] +
            [velocity[j:j+valid]/4. for j in (2, 5)])
        inward = np.array([r['x'] is not None and r['x'][4] < -.9 for r in public])
        late = np.zeros(n, bool)
        for leg in d['placements']['delivered']:
            if leg['near_contact'] is not None and leg['near_landed']:
                t = leg['near_contact']['step']-1
                late[max(0, t-7):t+1] = True
        result.append(dict(id=record['id'], keys=keys[cursor:cursor+n],
            residual=residuals[cursor:cursor+n], u=u, q=q, ref=ref, base=base,
            base_u=base_u, low_u=low_u, high_u=high_u, future=future,
            inward=inward, paid_last8=late, public=public))
        cursor += n
    return result


def sampled(mask):
    ids = np.flatnonzero(mask)
    return ids[np.linspace(0, len(ids)-1, min(384, len(ids)), dtype=int)] if len(ids) else ids


def baseline(training, held, ids, stride, lo, hi):
    reader = original.Player('raw')
    reader.keys = np.concatenate([r['keys'] for r in training])
    reader.targets = np.concatenate([r['residual'] for r in training])
    reader.tree = cKDTree(reader.keys)
    adjustment = np.array([reader.adjustment(held['keys'][i]) for i in ids])
    return np.clip((np.clip(held['base'][ids]+adjustment, lo, hi)-held['ref'][ids])/stride, -.8, .8)


def grade():
    p = check()
    os.sched_setaffinity(0, {0})
    if os.getpriority(os.PRIO_PROCESS, 0) < 5:os.nice(5-os.getpriority(os.PRIO_PROCESS, 0))
    wall, cpu = monotonic(), process_time()
    full_stride, full_lo, full_hi = geometry()
    stride, lo, hi = (v[:5] for v in (full_stride, full_lo, full_hi))
    _write(ROOT/'static-geometry.json', dict(stride=full_stride.tolist(), low=full_lo.tolist(), high=full_hi.tolist(),
        new_controlled_transitions=0, native_rollout_features=False))
    data = tapes(p, stride, lo, hi)
    rows, fits = [], []
    for fold, withheld in enumerate(FOLDS):
        train = [d for i, d in enumerate(data) if i not in withheld]
        models = {}
        for mode in MODES:
            start = process_time()
            model, audit = actor.train(train, mode == 'commands_and_encoders')
            actor.save(ROOT/f'fold-{fold}-{mode}.npz', model)
            models[mode] = model
            fits.append(dict(fold=fold, mode=mode, audit=audit, cpu_s=process_time()-start))
            print('fit', fold, mode, round(fits[-1]['cpu_s'], 2), flush=True)
        for i in withheld:
            d = data[i]
            predictions = {m: actor.predict(model, d) for m, model in models.items()}
            detail = dict(release=d['id'], fold=fold, future_state_teacher_forced=False,
                sensor_body_trajectory_teacher_forced=True, sensor_clocks=len(d['keys']), sections={})
            for section in ('paid_last8', 'inward'):
                ids = sampled(d[section])
                if not len(ids):continue
                target = d['u'][ids]
                strong = abs(target) > .13
                outputs = {m: value[0][ids] for m, value in predictions.items()}
                outputs['TT487'] = baseline(train, d, ids, stride, lo, hi)
                detail['sections'][section] = dict(clocks=len(ids), strong_axes=int(strong.sum()),
                    models={m: dict(squared_error=float(np.sum((v-target)**2)),
                        rms=float(np.sqrt(np.mean((v-target)**2))),
                        wrong=int(np.sum((v*target < -.013) & strong))) for m, v in outputs.items()})
            valid = len(d['future'])
            ids = sampled(d['inward'][:valid])
            detail['future_information'] = {}
            for mode, (_, future) in predictions.items():
                error = future[ids]-d['future'][ids]
                detail['future_information'][mode] = dict(
                    command_rms=float(np.sqrt(np.mean(error[:, :25]**2))),
                    displacement_rms_rad=float(np.sqrt(np.mean(error[:, 25:35]**2))*.15),
                    velocity_rms_rad_s=float(np.sqrt(np.mean(error[:, 35:]**2)))*4.)
            rows.append(detail)
            print('held', d['id'], {m: detail['sections']['paid_last8']['models'][m]['wrong']
                for m in ('TT487', *MODES)} if 'paid_last8' in detail['sections'] else 'no paid contact', flush=True)
        _write(ROOT/'progress.json', dict(protocol=_hash(PLAN), completed_folds=fold+1, fits=fits, rows=rows))
    pooled = {}
    for section in ('paid_last8', 'inward'):
        parts = [r['sections'][section] for r in rows if section in r['sections']]
        n = sum(r['clocks'] for r in parts)
        strong = sum(r['strong_axes'] for r in parts)
        pooled[section] = {m: dict(clocks=n, strong_axes=strong,
            rms=float(np.sqrt(sum(r['models'][m]['squared_error'] for r in parts)/(5*n))),
            wrong=sum(r['models'][m]['wrong'] for r in parts),
            wrong_fraction=sum(r['models'][m]['wrong'] for r in parts)/strong) for m in ('TT487', *MODES)}
    # Timing uses scalar, complete public actor calls, not vectorized arrays.
    timing = {}
    sample = data[FOLDS[-1][0]]
    for mode in MODES:
        reader = actor.Player(ROOT/f'fold-3-{mode}.npz')
        for row in sample['public'][:min(1000, len(sample['public']))]:
            reader.command(None if row['x'] is None else np.asarray(row['x']),
                np.asarray(row['q']), np.asarray(row['ref']), full_stride, full_lo, full_hi)
        timing[mode] = dict(controls=reader.calls, cpu_s=reader.cpu, ms_per_control=1000*reader.cpu/reader.calls,
            previous_control='own clipped issued output', observation_stream='held archived teacher',
            autonomous_native_game=False)
    decision = {}
    for mode in MODES:
        late = pooled['paid_last8'][mode]['wrong']
        reference = pooled['paid_last8']['TT487']['wrong']
        direction = late <= .85*reference
        rms = pooled['inward'][mode]['rms'] <= pooled['inward']['TT487']['rms']
        quick = timing[mode]['ms_per_control'] < 1.
        decision[mode] = dict(direction_pass=direction, inward_rms_pass=rms, runtime_pass=quick,
            pass_all=direction and rms and quick, late_relative_wrong_reduction=1.-late/reference)
    result = dict(protocol_sha256=_hash(PLAN), rows=rows, fits=fits, pooled=pooled,
        runtime=timing, gate=decision, any_native_gate_pass=any(d['pass_all'] for d in decision.values()),
        actual_new_game_controls=0, new_game_returns=0, new_images=0,
        teacher_sensor_streams=True, cpu_s=process_time()-cpu, wall_s=monotonic()-wall)
    _write(ROOT/'diagnostic.json', result)
    print('decision', decision, 'CPU', result['cpu_s'], flush=True)


if __name__ == '__main__':
    arg = ArgumentParser();arg.add_argument('mode', choices=('seal', 'grade'));a = arg.parse_args()
    seal() if a.mode == 'seal' else grade()
