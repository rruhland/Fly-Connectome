"""Measure the adjacent blade and jaw interface omitted by nonadjacent CAD."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import tt1054_witness as witness
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_so101 import BLADE, GRIP_BODY

C, W, race = witness.C, witness.W, witness.race


def inspect(model, qpos):
    data = W.mujoco.MjData(model)
    data.qpos[:] = qpos
    W.mujoco.mj_kinematics(model, data)
    blade = model.geom(BLADE).id
    parts = {}
    for name in (GRIP_BODY, 'learner_moving_jaw_so101_v1', 'learner_wrist_camera_mount',
                 C.board.CAMERA_BODY):
        distances = [(float(W.mujoco.mj_geomDistance(model, data, blade, j, .5, None)), j)
                     for j in range(model.ngeom)
                     if model.geom_bodyid[j] == model.body(name).id and model.geom_group[j] != 3]
        gap, index = min(distances)
        parts[name] = dict(gap_m=gap, geometry=index, name=model.geom(index).name)
    return parts


def run():
    original = _read(C.board.MODEL)['winner']['spec']
    axes = np.array(original['axes']) @ Rotation.from_rotvec(C.TURN, degrees=True).as_matrix()
    ready = _read(C.S.C.NEAR.source.PLAN)['ready']
    f = race.path('online', 0)
    game = _read(f)
    assert game['protocol'] == _hash(race.PLAN)
    rows = []
    with (C.board.builder(dict(original, axes=axes.tolist())), C.S.C.speed.fast_court(),
          W.court(ready) as (a, court)):
        a.model.camera(C.WRIST_CAMERA).fovy[0] = C.FOV
        camera = a.model.body(C.board.CAMERA_BODY)
        dock = a.model.body('learner_wrist_camera_mount')
        for point in game['points']:
            with C.S.C.NEAR.local.partner.enabled([]):
                a.launch(point['shot'], card=point['card'])
                a.partner.reset(seed=point['card']['seed'])
                rows.append(dict(launch=point['card']['id'], parts=inspect(court.model, a.data.qpos)))
        result = dict(script=_hash(Path(__file__)), source=_hash(f), protocol=game['protocol'],
                      aperture=camera.pos.tolist(), board_axes=C.board.matrix(camera.quat).tolist(),
                      module_g=float(1000*(camera.mass[0]+dock.mass[0])),
                      lens_fovy=float(a.model.camera(C.WRIST_CAMERA).fovy[0]), resets=rows)
        print(result)
        _write(race.ROOT/'fixture.json', result)


if __name__ == '__main__':
    run()
