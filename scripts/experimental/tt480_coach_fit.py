"""Seal and fit actual observed-body coaching, without any physical rollout."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from . import tt480_transition_actor as actor
from .tt4_transfer_trial import _hash, _read, _write

ROOT = actor.ROOT
PLAN = ROOT/'fit.protocol.json'
MODEL = ROOT/'initial.npz'
TEACHERS = Path('artifacts/tt476_teacher_capacity/teacher')
SOURCE_PLAN = Path('artifacts/tt476_teacher_capacity/protocol.json')


def stride():
    # Existing physically used rails: inferred from actual issued ref increments,
    # then verified against the native installation before any TT480 action.
    return np.array([.08666666666666667]*5+[.06666666666666667])


def seal():
    files = sorted(TEACHERS.glob('*.json.gz'))
    if len(files) < 5:
        raise ValueError('Wait for varied physically verified coaching')
    p = dict(schema='tt480_encoder_transition_distillation_v1',
        files={str(f): _hash(f) for f in files}, source_plan_sha256=_hash(SOURCE_PLAN),
        code={str(Path(actor.__file__)): _hash(Path(actor.__file__)),
              str(Path(__file__)): _hash(Path(__file__))},
        horizon_controls=actor.HORIZON, actor_width=768, inverse_width=384, ridge=.20,
        public_inputs='Current/lagged public6D RGB ball fit, observed q/qdot, own servo reference lag and preceding issued increment. Only causal history. No teacher_ref, base_ref, simulator state, contact time, target, ID, seed or future frame enters execution.',
        learning='Predict actual6-control attained delta-q and velocity, then map desired transition/current body through a separate learned inverse to one continuous signed increment. Fixed random tanh features with linear/ridge readouts; no backprop, action library, candidate search or stroke plan. All teacher transitions including failed endings are retained. Runtime initially holds neutral only until first actual public inward phase, preserving identical initial feed.',
        diagnostic='Withhold complete teacher2988 point for observational cross-release inverse/transition assessment; it is a teacher-development check, not an independent physical exam. Then fit all sealed teacher points once. Report inverse and composed command RMS and transition errors, not only teacher-forced prediction.',
        carry='On-policy actual expert blocks add observed transitions; inverse learns all actual transition rows, actor learns only windows whose6 actual issued commands were all owned by the expert. Old earned examples retained. Normalization/random features stay frozen across updates; only fitted readout weights change.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError('Do not add demonstrations after sealing the initial endpoint')
    _write(PLAN, p)
    print('sealed', _hash(PLAN), 'teacher points', len(files), flush=True)


def samples():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f, h in p['files'].items()):
        raise ValueError('Actual coaching tape changed')
    home = _read(SOURCE_PLAN)['ready']
    result = []
    for f in p['files']:
        d = _read(Path(f))
        r = d['record']
        z = r['public_demonstration']
        if [s['u'] for s in z] != r['actions']:
            raise ValueError('Public commands differ from actual actuation')
        sample = actor.pack(z, home, stride())
        result.append((d['id'], sample, d['summary']))
    return home, result


def quality(package, samples):
    inv = actor.Readout(package['inverse'])
    body = actor.Readout(package['actor'])
    X = np.concatenate([s['actor'] for s in samples])
    C = np.concatenate([s['inverse_context'] for s in samples])
    G = np.concatenate([s['goal'] for s in samples])
    U = np.concatenate([s['action'] for s in samples])
    predicted_goal = body.predict(X)
    inverse_u = np.clip(inv.predict(np.c_[C, G]), -.8, .8)
    composed = np.clip(inv.predict(np.c_[C, predicted_goal]), -.8, .8)
    return dict(rows=len(U), inverse_command_rms=float(np.sqrt(np.mean((inverse_u-U)**2))),
        composed_command_rms=float(np.sqrt(np.mean((composed-U)**2))),
        attained_delta_q_rms_rad=float(np.sqrt(np.mean(((predicted_goal-G)[:, :5]*.15)**2))),
        attained_velocity_rms_rad_s=float(np.sqrt(np.mean(((predicted_goal-G)[:, 5:]*4.)**2))))


def fit():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f, h in p['code'].items()):
        raise ValueError('Sealed architecture changed')
    wall, cpu = monotonic(), process_time()
    home, data = samples()
    development = [s for i, s, r in data if i != 2988]
    held = [s for i, s, r in data if i == 2988]
    if not held:
        raise ValueError('Need complete distinct61-return development point')
    diagnostic = actor.fit(development)
    score = quality(diagnostic, held)
    package = actor.fit([s for i, s, r in data])
    actor.save(MODEL, package, home)
    _write(ROOT/'initial-fit.json', dict(protocol_sha256=_hash(PLAN), model_sha256=_hash(MODEL),
        source_points=[dict(release=i, legal=r['legal'], powered=r['powered'], ticks=r['ticks']) for i, s, r in data],
        held_teacher_development=score, training=quality(package, [s for i, s, r in data]),
        independent_physical_qualification=False, native_controls=0, new_renders=0,
        cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-wall))
    print('held teacher development', score, flush=True)
    print('initial model', _hash(MODEL), 'CPU', process_time()-cpu, flush=True)


if __name__ == '__main__':
    p = ArgumentParser();p.add_argument('mode', choices=('seal', 'fit'));a = p.parse_args()
    seal() if a.mode == 'seal' else fit()
