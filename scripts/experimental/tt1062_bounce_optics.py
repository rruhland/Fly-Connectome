"""Camera and attachment checks, stationary commands only. No learned controller."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from . import tt462_streak_witness as witness, tt1051_wrist_course as prior
from . import tt1060_bounce_world as W, tt1061_wrist_bounce as V, tt1063_bounce_replay as audit
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_so101 import BLADE, CAMERA_BODY, GRIP_BODY, WRIST_CAMERA
from .tt29_vision import Rig

ROOT = Path('artifacts/tt1062_bounce_optics')
SEEDS = [0, 1, 2, 3]


def mount(turned):
    if not turned:
        return nullcontext()
    old = _read(prior.board.MODEL)['winner']['spec']
    axes = np.array(old['axes']) @ Rotation.from_rotvec(prior.TURN, degrees=True).as_matrix()
    return prior.board.builder(dict(old, axes=axes.tolist()))


def installation(turned):
    """Rebuild the earlier regulation station and inspect its original CAD pairs."""
    ready = _read(prior.S.C.NEAR.source.PLAN)['ready']
    with mount(turned), witness.court(ready) as (a, check):
        if turned:
            a.model.camera(WRIST_CAMERA).fovy[0] = prior.FOV
        guard = check.arm
        m = guard.model
        group = {GRIP_BODY, 'learner_moving_jaw_so101_v1', 'learner_wrist_camera_mount', CAMERA_BODY}
        guard.grip = [i for i, b in enumerate(m.geom_bodyid)
                      if m.body(b).name in group and m.geom_group[i] != 3]
        pairs = {frozenset((i, j)) for i, j in zip(guard.first, guard.second, strict=True)}
        count = sum(frozenset((g, m.geom(BLADE).id)) in pairs for g in guard.grip)
        shape = audit.shell_vertices(guard, a)
        sensor = Rig.from_arena(a).wrist
        # Compare both gripper boards in the same bounce pose. A negative
        # depth places the target behind the image plane at every focal length.
        heights = np.array([.026, .026 + W.RISE, .20, .28])
        points = W.CENTER + np.outer(heights, np.array([0., 0., 1.]))
        depths = sensor.at(W.READY).project(points)[:, 2]
        return dict(earlier_ready=ready, checked_adjacent_pairs=count,
                    blade=m.geom(BLADE).pos.tolist(), shells=shape,
                    aperture=m.body(CAMERA_BODY).pos.tolist(),
                    height_over_blade_m=heights.tolist(), optical_depth_m=depths.tolist())


def passive(w, view):
    rows, errors = [], []
    for seed in SEEDS:
        w.reset(seed)
        missed = []
        while True:
            x, _, _ = w.observe()
            if seed == 0 and w.ticks == 11:
                for key, rgb in w.rgb().items():
                    Image.fromarray(rgb).save(ROOT/f'{view}-{key}.png')
            if x is None:
                missed.append(w.ticks)
            else:
                # Private position read only by the evaluator after perception.
                errors.append(float(np.linalg.norm(x[:3] - w.arena.ball) * 1000))
            if w.step(np.zeros(6)):
                break
            if w.ticks > 600:
                raise RuntimeError('Stationary run did not reach a terminal state')
        tape = w.record()
        w.reissue(tape, verify_rgb=False)
        rows.append(dict(missing=missed, tape=tape))
        print(view, seed, tape['ticks'], tape['score'], len(missed), flush=True)
    path = ROOT/f'{view}.json.gz'
    _write(path, rows)
    return dict(file=_hash(path), estimates=len(errors), ticks=sum(r['tape']['ticks'] for r in rows),
                position_mm=np.percentile(errors, [50, 95, 100]).tolist(),
                scores=[r['tape']['score'] for r in rows])


def run():
    ROOT.mkdir(exist_ok=True)
    rigs = {key: installation(key == 'TT1051') for key in ('TT905', 'TT1051')}
    results = {}
    for view in ('fixed', 'hybrid', 'wrist'):
        w = W.BounceWorld() if view == 'fixed' else V.WristWorld(view=view)
        try:
            results[view] = passive(w, view)
        finally:
            w.close()
    baseline = _read(ROOT/'fixed.json.gz')
    for view in ('hybrid', 'wrist'):
        for a, b in zip(baseline, _read(ROOT/f'{view}.json.gz'), strict=True):
            assert a['tape']['events'] == b['tape']['events']
    files = [Path(__file__), Path(W.__file__), Path(V.__file__), Path(audit.__file__),
             Path(witness.__file__), prior.S.C.NEAR.source.PLAN, prior.PLAN, prior.board.MODEL]
    files.extend(sorted(ROOT.glob('*.png')))
    pins = {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}
    _write(ROOT/'summary.json', dict(pins=pins, rigs=rigs, seeds=SEEDS, views=results))


if __name__ == '__main__':
    run()
