"""Native gripper-camera setup and matched optical pilot on recorded motor commands."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import tt93_open_wrist_fixture as board, tt895_right_rehearsal as replay
from . import tt905_confirmation as source, tt1050_wrist as eye
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_so101 import WRIST_CAMERA
from .tt29_fast_camera import StereoRenderer
from .tt29_vision import Rig

ROOT = Path('artifacts/tt1051_wrist_course')
PLAN = ROOT/'protocol.json'
START = ROOT/'calibration.json'
S, O = replay.S, replay.O
OPTIC = replay.W.A.roi.V.CAM_CHECKPOINT
TURN = [23., -39., 0.]
FOV = 57.


def game(i):
    return source.ROOT/f'carry-{i:02}.json.gz'


def point(i):
    return _read(game(i))['points'][int(i == 0)]


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), Path(eye.__file__), Path(board.__file__), board.MODEL,
             OPTIC, source.PLAN, *(game(i) for i in range(10))]
    pins = {str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files}
    _write(PLAN, dict(pins=pins, practice=[0, 1], test=list(range(2, 10)), turn=TURN, fovy=FOV,
        method='Development pilot. Move the 384x288 57 degree right camera onto the TT93 '
        'gripper carrier. Rebuild the rigid board and struts at a new angle. Keep the '
        'left camera fixed. Supply the historical TT93 nominal axes, known aperture, '
        'arm dimensions and camera intrinsics. Learn orientation from image pairs and '
        'encoder timestamps. Two inspected TT905 practice prefixes then eight other '
        'historical prefixes. First 120 controls up to point end. Compare at 60 Hz on '
        'the same moving arm and flights. Fixed stereo is a separate control. '
        'Native state only grades the estimates after each call. Report every incoming '
        'tick in -1.53 to -.5 m with longitudinal velocity below -1.1 m/s.'))


@contextmanager
def world(core):
    old = _read(board.MODEL)['winner']['spec']
    axes = np.array(old['axes']) @ Rotation.from_rotvec(TURN, degrees=True).as_matrix()
    # Rebuild the actual opaque board, struts and inertias with this seat.
    with board.builder(dict(old, axes=axes.tolist())):
        S.C.worker([core])
    a, (wide, _, stride, low, high) = S.M.WORLD[0]
    a.max_steps = 10000
    a.model.camera(WRIST_CAMERA).fovy[0] = FOV
    rig = Rig.from_arena(a)
    assert rig.fixed['right'].focal == rig.wrist.lens.focal
    # Strip the installed orientation out of the kinematic model before the
    # learner is constructed. Carry only nominal TT93 axes from the old drawing.
    nominal = rig.wrist.remount(old['aperture'], old['axes'])
    camera = StereoRenderer(a)
    camera.cameras[1].fixedcamid = a.model.camera(WRIST_CAMERA).id
    try:
        with patch.object(S.M.C.core, 'draw', source.E.W.A.DRAW):
            yield a, camera, wide, rig, nominal, (stride, low, high)
    finally:
        camera.close()
        S.M.WORLD[1].__exit__(None, None, None)
        S.C.BACKEND[0].__exit__(None, None, None)


def capture(camera):
    frames = camera.capture()
    return dict(left=frames['left'], wrist=frames['right'])


def grade_error(memory, rig, nominal, q):
    # Evaluation only. Never return an angle to the controller.
    delta = memory.at(nominal.at(q)).rotation @ rig.wrist.at(q).rotation.T
    return float(np.degrees(Rotation.from_matrix(delta).magnitude()))


def evaluate(rows):
    targets = [r for r in rows if -1.53 <= r['evaluation'][1] <= -.5 and r['evaluation'][4] < -1.1]
    stats = {}
    for role in rows[0]['estimates']:
        readings = [r for r in targets if r['estimates'][role] is not None]
        errors = np.array([np.subtract(r['estimates'][role], r['evaluation']) for r in readings])
        def percentiles(offset, factor):
            if not len(errors):
                return None
            value = factor * np.linalg.norm(errors[:, offset:offset + 3], axis=1)
            return np.percentile(value, [50, 90]).tolist()
        stats[role] = dict(n=len(targets), estimates=len(readings),
                           incoming=sum(r['estimates'][role][4] < -.85 for r in readings),
                           position_mm=percentiles(0, 1000.), velocity_mps=percentiles(3, 1.))
    return stats


def run(core):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    results, rows = [], []
    memory = eye.Registration()
    with world(core) as (a, camera, wide, rig, nominal, _):
        for i in p['practice'] + p['test']:
            training = i in p['practice']
            pt = point(i)
            left = rig.fixed['left']
            moving = eye.WristVision(left, nominal, OPTIC, memory=memory)
            if not training:
                old = eye.WristVision(left, nominal, OPTIC, learn=False)
                exact = eye.WristVision(left, rig.wrist, OPTIC, learn=False)
                mono = eye.WristVision(left, None, OPTIC, learn=False)
                fixed = replay.W.A.roi.V.Interleaved(rig, a.control_dt, False).base
            before = process_time()
            angles, trace = [], []
            with S.C.NEAR.local.partner.enabled([]):
                a.launch(pt['shot'], card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                for t, u in enumerate(pt['actions'][:120]):
                    q = a.joints.copy()
                    frames = capture(camera) if t%2 == 0 else None
                    answers = dict(online=moving.step(t, frames, q))
                    if not training:
                        answers['stale'] = old.step(t, frames, q)
                        answers['surveyed'] = exact.step(t, frames, q)
                        answers['mono'] = mono.step(t, None if frames is None else {'left':frames['left']}, q)
                        both = wide.capture() if frames is not None else None
                        answers['fixed'] = eye.observed(fixed, t, both, q)
                    if t%10 == 0:
                        angles.append([t, memory.count, grade_error(memory, rig, nominal, q)])
                    trace.append(dict(t=t, q=q.tolist(), evaluation=np.r_[a.ball, a.velocity].tolist(),
                                      estimates={k: None if v is None else v.tolist() for k,v in answers.items()}))
                    end, cap, _ = O.advance(a, u)
                    assert not cap
                    if end:
                        break
            if not training:
                rows.extend(trace)
            if i == p['practice'][-1]:
                _write(START, memory.checkpoint())
            rec = dict(index=i, launch=pt['card']['id'], cpu=process_time()-before,
                       angles=angles, end_deg=grade_error(memory, rig, nominal, q),
                       stats=evaluate(trace), trace=trace)
            results.append(rec)
            print(i, memory.count, rec['end_deg'], rec['stats'], flush=True)
            _write(ROOT/'records.json.gz', dict(protocol=_hash(PLAN), results=results))
    stats = evaluate(rows)
    print(stats, flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), prior=_hash(START), stats=stats,
                                     runs=[{k:v for k,v in r.items() if k!='trace'} for r in results]))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('design', 'run'))
    parser.add_argument('--core', type=int, default=3)
    args = parser.parse_args()
    design() if args.stage == 'design' else run(args.core)
