"""CL1538. Static SO-101 CAD and first-offer camera check. No motion interface."""
from itertools import product
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import desk_cameras as view
from .arrival_skill_alternative import PREFIX, TICK

ROOT = Path('artifacts/cl1538_arrival_posture')
POSES = ROOT/'poses.json.gz'
PAN = (0, -30, 30, -60, 60)
PERIODS = np.arange(6, 19)
OFFSET = .066
READY = np.array([11, -321, -316, 637, -480])*TICK


def grid(limits):
    yield READY.copy()
    for pan, a, b in product(PAN, range(-95, 100, 5), range(-90, 95, 5)):
        q = np.r_[READY[0]+np.deg2rad(pan), np.deg2rad([a, b, -a-b]), READY[4]]
        if np.min(np.minimum(q-limits[:, 0], limits[:, 1]-q)) >= 34*TICK:
            yield q


def lenses(group):
    """Stop the simulator before the first world is created. Read assembled virtual lenses."""
    from . import response_preload_play as job

    class Captured(Exception):
        pass

    def take(self, rig, *args):
        frame = view.Frame(None, np.zeros(3), np.eye(3))
        pair.extend([rig.table(), rig.wrist(frame)])
        raise Captured

    pair = []
    with job.condition(group, 'base') as run:
        play = run.play
        item = list(play.offers(group))[0]
        learner = play.Calibration(play.ROLES[0])
        with play.sim.play.engine(play.SCRIPT) as engine:
            try:
                with (patch.object(play.sim.play.desk.World, '__init__', take),
                      play.episode(engine, group, item, None, learner)):
                    raise AssertionError('No rig')
            except Captured:
                pass
    assert len(pair) == 2
    return pair


def pack(camera):
    return dict(eye=camera.eye.tolist(), axes=camera.axes.tolist(), focal=camera.focal,
                width=camera.width, height=camera.height)


def margin(camera, points):
    uv = camera.project(points)
    if uv is None:
        return -1.e6
    return float(np.minimum(uv, [camera.width-1, camera.height-1]-uv).min())


def ball_margin(camera, positions):
    """Exact tangent circle of each sphere, sampled as in the development renderer."""
    pos = positions-camera.eye
    radius = .02
    axis = np.cross(pos, camera.axes[1])
    axis /= np.maximum(1.e-12, np.linalg.norm(axis, axis=1, keepdims=True))
    other = np.cross(pos, axis)
    other /= np.maximum(1.e-12, np.linalg.norm(other, axis=1, keepdims=True))
    k = radius**2/np.maximum(radius**2, np.sum(pos**2, axis=1))
    center = positions-k[:, None]*pos
    ring = np.stack([axis, other], axis=1)
    pts = center[:, None]+radius*np.sqrt(1-k[:, None, None])*(view.CIRCLE@ring)
    ray = (pts-camera.eye)@camera.axes.T
    uv = ray[:, :, :2]*(camera.focal/np.maximum(.002, ray[:, :, 2:]))
    room = [camera.width-1, camera.height-1]*np.array([.5, .5])
    result = (room-abs(uv)).min((1, 2))
    result[(pos@camera.axes[2] <= radius+.002) | (ray[:, :, 2] <= .002).any(1)] = -1.e6
    return result


def sightline(camera, center, direction):
    z = np.r_[.026, .235, .026+9.81*(PERIODS/60)**2/2]
    rim = np.tile(center, (2*len(view.CIRCLE), 1))
    rim[:, :2] += .076*np.tile(view.CIRCLE, (2, 1))
    rim[:, 2] += np.repeat([.006, -.006], len(view.CIRCLE))
    balls = np.tile(center+OFFSET*direction, (len(z), 1))
    balls[:, 2] += z
    return np.r_[margin(camera, rim), ball_margin(camera, balls)]


class Station:
    def __init__(self):
        import mujoco
        from scripts.experimental import tt24_bounce, tt29_arm_clearance
        self.mj = mujoco
        self.arena = a = tt24_bounce.BounceArena(view='none', fixture=tt24_bounce.TABLE_EDGE, detail='cad')
        self.guard = tt29_arm_clearance.ArmClearance(a._model)
        m = a._model
        self.limits = m.actuator_ctrlrange[:5].copy()
        for i, name in enumerate(tt24_bounce.AXES[:5]):
            np.testing.assert_allclose(self.limits[i], m.joint('learner_'+name).range)
        self.rated = m.actuator_forcerange[:5, 1]
        self.body = m.body('learner_paddle').id
        self.pose(READY)
        self.origin = a._data.geom_xpos[a._blade].copy()

    def pose(self, q):
        from scripts.experimental.tt19_so101 import _GRASP_POS
        a = self.arena
        m, d = a._model, a._data
        self.mj.mj_resetData(m, d)
        d.qpos[a._joint_position] = np.r_[q, -.10]
        a._ball_position[:] = [0, 0, 3]
        self.mj.mj_kinematics(m, d)
        grip = d.xmat[a._grip].reshape(3, 3)
        d.qpos[a._paddle:a._paddle+3] = d.xpos[a._grip]+grip@_GRASP_POS
        d.qpos[a._paddle+3:a._paddle+7] = d.xquat[a._grip]
        self.mj.mj_forward(m, d)

    def inspect(self, q):
        self.pose(q)
        a = self.arena
        m, d = a._model, a._data
        jac = np.empty((3, m.nv))
        center = d.geom_xpos[a._blade].copy()
        self.mj.mj_jac(m, d, jac, None, center, a._grip)
        axes = a._joint_velocity[:5]
        lever = -jac[2, axes[1:4]]
        # The free paddle's weight must be transmitted through the gripper.
        self.mj.mj_jac(m, d, jac, None, d.xipos[self.body], a._grip)
        torque = d.qfrc_bias[axes]-m.body_mass[self.body]*m.opt.gravity@jac[:, axes]
        load = float((abs(torque)/self.rated).max())
        clearance = min((c for _, _, c in self.guard.distances(d, update=False)), default=.01)
        normal = d.geom_xmat[a._blade].reshape(3, 3)[:, 2]
        tilt = float(np.rad2deg(np.arccos(np.clip(normal[2], -1., 1.))))
        return dict(q=q.tolist(), center=(center-self.origin).tolist(), lever=lever.tolist(),
                    torque=torque.tolist(), load=load, clearance=float(clearance), tilt=tilt,
                    original=bool(abs(q-READY).max() <= 34*TICK),
                    usable=bool(load <= 1 and clearance >= -self.guard.tolerance and tilt <= 1.))


def route(station, q):
    steps = int(np.ceil(np.rad2deg(abs(q-READY).max())))
    states = [station.inspect(z) for z in np.linspace(READY, q, max(2, steps+1))]
    return dict(samples=len(states), valid=all(r['usable'] for r in states),
                load=max(r['load'] for r in states), clearance=min(r['clearance'] for r in states))


def main():
    from . import release_learning, paired_lift_prefix
    from scripts.experimental import tt24_bounce as b, tt19_so101 as arm, tt20_fixture, tt29_arm_clearance
    files = [Path(__file__), ROOT/'PROTOCOL.md', PREFIX, Path(view.__file__), b.MODEL_PATH, arm.SOURCE_MODEL,
             *(Path(m.__file__) for m in (b, arm, tt20_fixture, tt29_arm_clearance)),
             *sorted((arm.ASSET_DIR/'assets').glob('*.stl'))]
    station = Station()
    cameras = [lenses(g) for g in range(4)]
    print('lenses', release_learning.cpu(), flush=True)
    rows = []
    wrist = [sightline(w, np.zeros(3), np.array([0., 1., 0.])) for _, w in cameras]
    for q in grid(station.limits):
        record = station.inspect(q)
        center = np.array(record['center'])
        fore = np.array([np.sin(q[0]), np.cos(q[0]), 0.])
        margins = np.array([sightline(s, center, fore) for s, _ in cameras])
        record.update(side=margins.round(3).tolist())
        rows.append(record)
    valid = np.array([r['usable'] for r in rows])
    sides = np.array([r['side'] for r in rows])
    print('all/static', len(rows), valid.sum(), 'current', sum(r['original'] for r in rows), flush=True)
    print('wrist', np.round(wrist))
    order = sorted(range(len(rows)), key=lambda i: (-round(sum(rows[i]['lever']), 9), np.linalg.norm(rows[i]['q']-READY)))
    eligible = ((sides >= 0) & (np.array(wrist)[None] >= 0))
    selection = []
    routes = {}
    for g in range(4):
        options = []
        for j in range(len(PERIODS)):
            mask = valid & eligible[:, g, :3].all(1) & eligible[:, g, 3+j]
            index = None
            for i in order:
                if mask[i]:
                    if str(i) not in routes:
                        routes[str(i)] = route(station, np.array(rows[i]['q']))
                    if routes[str(i)]['valid']:
                        index = i
                        break
            options.append(dict(count=int(mask.sum()), index=index))
        print('group', g, options, flush=True)
        selection.append(options)
    station.arena.close()
    with gzip.open(POSES, 'xt') as f:
        json.dump(dict(rows=rows, limits=station.limits.tolist(), rated=station.rated.tolist(),
                       cameras=[[pack(a), pack(b)] for a, b in cameras], wrist=np.array(wrist).tolist(),
                       selection=selection, routes=routes, cpu=release_learning.cpu(), pins=paired_lift_prefix.pins(files)),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
