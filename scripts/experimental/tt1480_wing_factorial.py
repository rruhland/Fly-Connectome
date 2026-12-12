"""Intervene independently on precontact forward paddle speed and pitch in practice."""

from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np
from scipy.optimize import lsq_linear

from . import tt1430_mixed_cuts as cuts, tt1470_wing_contact as geometry
from .tt4_transfer_trial import _hash, _read, _write

P = cuts.P
ROOT = Path('artifacts/tt1480_wing_factorial')
PLAN = ROOT / 'protocol.json'
ROLES = ('prior', 'speed', 'pitch', 'speed_pitch')
TARGETS = np.zeros((len(ROLES), 8))
TARGETS[[1, 3], 6] = .45
TARGETS[[2, 3], 4] = -6.
SCALE = np.array([.006, .008, .006, 2., 2., .14, .16, .14])
PROBE = .28


@lru_cache(maxsize=2)
def instrumented(latch):
    referee = P.V.C.B.inject

    def observe(source):
        source = referee(source)
        trace = '''std::copy(d->qpos + pos, d->qpos + pos + 3, record);
                    std::copy(d->qvel + vel, d->qvel + vel + 3, record + 3);'''
        touch = 'approach[18] = hit ? 1. : 0.;'
        assert source.count(trace) == source.count(touch) == 1
        return source.replace(trace, '''double twist[6];
                    mj_objectVelocity(model, d, mjOBJ_GEOM, blade, twist, 0);
                    std::copy(twist + 3, twist + 6, record);''').replace(touch, touch + '''
                            double twist[6];
                            mj_objectVelocity(model, d, mjOBJ_GEOM, blade, twist, 0);
                            std::copy(twist + 3, twist + 6, approach + 10);''')

    with patch.object(P.V.C.B, 'inject', observe):
        return P.V.compiled.__wrapped__(True) if latch else P.V.J.compiled.__wrapped__()


def native(arena, sim, cut, latch, tapes):
    trace = np.full((len(tapes), 120, 17), np.nan)
    raw = sim.trajectories
    operator = instrumented(latch)

    def observe(*args, **kwargs):
        return raw(*args, traces=trace, **kwargs)

    cut.restore(arena)
    with (patch.object(P.V.C, 'compiled', lambda: operator),
          patch.object(sim, 'trajectories', observe)):
        result = P.E.measure(sim, cut.args, tapes)
    return result, trace


def at_clock(arm, trace, clock):
    center, normal = geometry.frame(arm, trace[:, clock, 6:11])
    angles = [geometry.direction(n) for n in normal]
    return np.column_stack([center, angles, trace[:, clock, :3]])


def perturbations(tape, clock):
    changes = []
    for block in np.array_split(np.arange(clock), 3):
        for joint in range(5):
            for sign in (-1., 1.):
                probe = np.zeros_like(tape)
                probe[block, joint] = sign * PROBE
                if np.any(np.clip(tape + probe, -.80, .80) != tape):
                    changes.append(probe)
    return np.asarray(changes)


def correction(response, error):
    scaled = response.T / SCALE[:, None]
    cost = np.vstack([scaled, .35*np.eye(len(response))])
    want = np.r_[error/SCALE, np.zeros(len(response))]
    return lsq_linear(cost, want, bounds=(0., 2.)).x


def calibrated(score, arm, base, clock, reference):
    # Only the body response at the fixed diagnostic clock enters this inverse.
    tapes = np.broadcast_to(base, (len(ROLES), *base.shape)).copy()
    for iteration in range(2):
        design, spans = [], []
        anchors = [tapes[0]] if iteration == 0 else tapes[1:]
        for tape in anchors:
            changes = perturbations(tape, clock)
            design.extend(np.concatenate([tape[None], np.clip(tape + changes, -.80, .80)]))
            spans.append(changes)
        _, trace = score(np.asarray(design))
        outcomes = at_clock(arm, trace, clock)
        start = 0
        for group, changes in enumerate(spans):
            now = outcomes[start]
            response = outcomes[start+1:start+1+len(changes)] - now
            assert np.isfinite(response).all()
            roles = range(1, len(ROLES)) if iteration == 0 else [group+1]
            for role in roles:
                step = correction(response, reference + TARGETS[role] - now)
                tapes[role] = np.clip(tapes[role] + np.einsum('i,ijk->jk', step, changes), -.80, .80)
            start += 1 + len(changes)
    return tapes


def contact_measure(approach, exit_velocity):
    if not approach[18]:
        return None
    center, normal = approach[4:7], approach[7:10]
    normal = normal * np.sign(normal[1])
    radius = np.linalg.norm(np.cross(approach[1:4]-center, normal))
    velocity = approach[10:13]
    return dict(time_controls=60*approach[0], center=center.tolist(), face=geometry.direction(normal).tolist(),
                blade=velocity.tolist(), normal_speed=float(velocity @ normal), radius_mm=1000*radius,
                exit=exit_velocity.tolist())


def trial(arena, sim, arm, record, point, window, cut, latch):
    def score(tapes):
        return native(arena, sim, cut, latch, tapes)

    tape = cuts.tape(point, window['t'])
    prior, trace = score(tape[None])
    np.testing.assert_allclose(prior['exit'][0, 2:5], record['checks'][1]['exit'], atol=1.e-7, rtol=0.)
    assert prior['legal'][0] == record['paid'] and bool(prior['approach'][0, 18]) == record['touched']
    clock = int(np.ceil(60*prior['approach'][0, 0] - 1.e-7)) - 2
    assert 6 <= clock < 26
    reference = at_clock(arm, trace, clock)[0]
    tapes = calibrated(score, arm, tape, clock, reference)
    result, trace = score(tapes)
    np.testing.assert_array_equal(result['legal'][0], prior['legal'][0])
    np.testing.assert_allclose(result['exit'][0, 2:5], prior['exit'][0, 2:5], atol=1.e-7, rtol=0.)
    np.testing.assert_array_equal(tapes[:, clock:], np.tile(tape[None, clock:], (len(ROLES), 1, 1)))
    return dict(prefix=record['prefix'], launch=record['launch'], family=record['family'], clock=clock,
                common=at_clock(arm, trace, clock).tolist(), legal=result['legal'].tolist(),
                contact=[contact_measure(a, v) for a, v in zip(result['approach'], result['exit'][:, 2:5], strict=True)],
                tape=tapes.tolist())


def stats(rows):
    legal = np.array([r['legal'] for r in rows])
    common = np.array([r['common'] for r in rows])
    change = common - common[:, :1]
    contrasts = [(i, j) for i, j in ((1, 0), (3, 2), (2, 0), (3, 1))]
    effects = []
    for edit, control in contrasts:
        delta = common[:, edit] - common[:, control]
        pairs = [(r['contact'][edit], r['contact'][control]) for r in rows
                 if r['contact'][edit] is not None and r['contact'][control] is not None]
        result = dict(contrast=[ROLES[edit], ROLES[control]], pairs=len(pairs),
                      common_median=np.median(delta, axis=0).tolist(),
                      common_center_shift_mm=float(1000*np.median(np.linalg.norm(delta[:, :3], axis=1))))
        for key in ('face', 'blade', 'normal_speed', 'radius_mm', 'exit', 'time_controls'):
            result[key] = np.median([np.subtract(a[key], b[key]) for a, b in pairs], axis=0).tolist()
        effects.append(result)
    return dict(n=len(rows), legal=legal.sum(0).tolist(), hit=[sum(r['contact'][i] is not None for r in rows)
                for i in range(len(ROLES))], saved=(legal & ~legal[:, :1]).sum(0).tolist(),
                lost=(~legal & legal[:, :1]).sum(0).tolist(),
                union=int(legal.any(1).sum()), common=np.median(change, axis=0).tolist(), effects=effects)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = {Path(__file__), Path(cuts.__file__), Path(geometry.__file__), Path(P.E.__file__), Path(P.V.__file__),
             Path(P.V.J.__file__), P.V.C.L.F.CPP, cuts.PLAN, cuts.DATA, cuts.ROOT/'summary.json', geometry.rotary.MODEL,
             geometry.ROOT/'summary.json'}
    files.update(Path(row['f']) for row in _read(cuts.ROOT/'summary.json')['rows'] if row['family'] != 'other')
    _write(PLAN, dict(roles=ROLES, targets=TARGETS.tolist(), scale=SCALE.tolist(), probe=PROBE,
        pins={str(path.resolve().relative_to(Path.cwd())):_hash(path) for path in sorted(files)},
        method='Teacher chooses common control one extra tick before last precontact boundary or '
               'corresponding closest approach on a prior miss. Vary bounded commands in three '
               'equal temporal blocks starting at onset and fit an inverse of paired native '
               'body response twice. Preserve center, yaw and lateral/vertical center velocity '
               'at that common control. Prescribe +.45 m/s court-forward speed, -6 degrees pitch, '
               'both or no change. All tapes use unchanged original commands from the common '
               'control onward. No result of a ball contact or point award enters the inverse. '
               'Report actual changes at common clock and each branch contact. Teacher mechanism test only.'))


def run(slot):
    start = process_time()
    plan = _read(PLAN)
    assert all(_hash(Path(path)) == sha for path, sha in plan['pins'].items())
    P.S.C.worker([int(slot)])
    arena = P.S.M.WORLD[0][0]
    sim = P.cache._env(arena).engine.predict
    motor, arm = P.T.motor('prior'), geometry.rotary.Arm()
    rows = []
    with P.T.course(arena), P.S.C.NEAR.local.partner.enabled([]):
        for sample in cuts.load(motor):
            if sample[0]['family'] == 'other':
                continue
            rows.append(trial(arena, sim, arm, *sample))
            print(len(rows), rows[-1]['launch'], rows[-1]['legal'], round(process_time()-start, 1), flush=True)
    old = {r['prefix'] for r in _read(geometry.ROOT/'summary.json')['rows']
           if not (r['prior'] or r['lesson_legal'] or r['sweep_legal'])}
    groups = {'all': rows, 'left': [r for r in rows if r['family'] == 'left'],
              'right': [r for r in rows if r['family'] == 'right'],
              'remaining': [r for r in rows if r['prefix'] in old]}
    report = {name:stats(group) for name, group in groups.items()}
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), rows=rows, results=report, cpu=process_time()-start))
    print(report)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
