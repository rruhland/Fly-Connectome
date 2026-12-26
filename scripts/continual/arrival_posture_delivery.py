"""CL1542. Challenge CL1538 through sensor, joint response and arm mechanics."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import arrival_posture as setup, arrival_skill_lever as lever, arm_profile
from .arrival_posture import ROOT as SOURCE, POSES, PREFIX, TICK, OFFSET, view
from .arrival_skill_lever import cycle

ROOT = Path('artifacts/cl1542_arrival_delivery')


def desk():
    records = arm_profile.logs.recorded()
    model = arm_profile.Profile()
    taps = {}
    errors = []
    for key, tape in arm_profile.logs.read(StringIO(records)):
        out = model.follow(tape)
        if int(key) > 50:
            errors.extend(out)
        if int(key) in (50, 58):
            taps[key] = model.model.w.reshape(3, 8).copy()
    assert list(taps) == ['50', '58']
    return taps, dict(source=arm_profile.logs.SOURCE, sha256=sha256(records.encode()).hexdigest(),
                      later=arm_profile.grade(errors), taps={k: v.tolist() for k, v in taps.items()})


def rates(p, period, taps=None):
    """Linear interpolation of measured changes conditional on command increments."""
    if taps is None:
        sampled = lever.operators(p, period)[1].reshape(period, len(cycle.END), -1)
        measured = np.einsum('tai,a->ti', sampled, 30*cycle.DURATION)
    else:
        delta = np.eye(period)-np.roll(np.eye(period), 1, axis=0)
        measured = -TICK*30*np.hstack([sum(c*np.roll(delta, i, axis=0) for i, c in enumerate(axis))
                                       for axis in taps])
    return np.repeat(measured, len(cycle.END), axis=0)


def window(times, at, period):
    return abs((times-at+period/2) % period-period/2) <= .5+1.e-9


def grade(speed, solution, n, fps):
    times = (np.arange(n)[:, None]+fps).ravel()
    def minimum(phase):
        return float(speed[window(times, phase, n)].min())
    return dict(fixed=minimum(solution['phase']), best=max(minimum(t) for t in times),
                peak=float(max(speed)))


def estimate(p, n, actual, angles, taps):
    result = {}
    for key, profile in {'sampled': None, **taps}.items():
        rigid = rates(p, n, profile)
        correction = sum(cycle.flex(rigid, mode) for mode in p[128:138].reshape(2, 5))
        labels = {}
        for variable in (False, True):
            matrix = lever.surface((rigid+variable*correction, rigid), angles, OFFSET)
            speed = matrix@np.array(actual['pitch']).ravel()
            values = grade(speed, actual, n, cycle.END)
            values['optimum'] = cycle.optimize(p, n, matrix, .5)['best']
            assert values['best'] <= values['optimum']+1.e-6
            labels['flex' if variable else 'rigid'] = values
        result[key] = labels
    return result


def lens(raw):
    return view.Lens(np.array(raw['eye']), np.array(raw['axes']), raw['focal'], raw['width'], raw['height'])


def beam(station, eye, center):
    """A central ray must reach the visible near side of a virtual ball."""
    a = station.arena
    vector = center-eye
    idx = np.array([-1], dtype=np.int32)
    distance = station.mj.mj_ray(a._model, a._data, eye, vector/np.linalg.norm(vector), None, True,
                                 a._ball_body, idx)
    if 0 <= distance < np.linalg.norm(vector)-.02:
        return station.guard.labels[int(idx[0])]
    return None


def images(station, lenses, q, height, seed):
    from .desk_marks import black_face
    station.pose(q)
    a = station.arena
    side, wrist = map(lens, lenses)
    c = a._data.geom_xpos[a._blade]-station.origin
    s, d = np.sin(q[0]), np.cos(q[0])
    basis = np.array([[d, s, 0], [-s, d, 0], [0., 0., 1.]])

    class Pair(view.Rig):
        def table(self):
            return side

        def wrist(self, frame):
            return view.Lens(c+basis@wrist.eye, wrist.axes@basis.T, wrist.focal, wrist.width, wrist.height)

    results = {}
    for key, z in [('empty', None), ('held', .235), ('low', .026), ('apex', height)]:
        center = None if z is None else c+basis@[0, OFFSET, z]
        frame = view.Frame(center, c, basis)
        path = None if z is None else beam(station, station.origin+side.eye, station.origin+center)
        record = dict(obstruction=path)
        for oriented in (False, True):
            stream = view.Stream(Pair(), view.Sensor(), oriented, seed)
            # Use the same exposure for both the static face and ball checks.
            image = stream.image(0., lambda t: frame)
            face, shape = black_face(image)
            detection = stream.read(0., lambda t: frame)
            ball = detection['ball']
            record['wrist' if oriented else 'side'] = dict(
                face=None if face is None else float(np.sqrt(np.linalg.eigvalsh(shape)[-1])),
                ball=None if ball is None else list(map(float, ball)))
        results[key] = record
    return results


def replay(station, q, solution):
    """A separate TT24 no-contact arm replay, with no empirical CL1277 flex added."""
    a = station.arena
    m, d, mj = a._model, a._data, station.mj
    pitch = np.array(solution['pitch']).T
    n = len(pitch)
    controls = np.tile(np.r_[q, -.10], (n, 1))
    controls[:, 1:4] += pitch*TICK
    assert np.max(abs(controls-np.roll(controls, 1, axis=0))) <= 8*TICK+1.e-7
    assert np.all(controls >= m.actuator_ctrlrange[:, 0]) and np.all(controls <= m.actuator_ctrlrange[:, 1])
    a._prepare_pose(controls[-1])
    a._ball_position[:] = [4., 4., 3.]
    mesh = int(round(1/(30*m.opt.timestep)))
    assert mesh == 16
    coords, inclinations, force, rate, gaps, held = [], [], [], [], [], []
    for repeat in range(10):
        for j, end in enumerate(controls):
            for k in range(1, mesh+1):
                d.ctrl[:] = controls[j-1]+(k/mesh)*(end-controls[j-1])
                mj.mj_step(m, d)
                if repeat < 8:
                    continue
                mj.mj_forward(m, d)
                pos = d.geom_xpos[a._blade]
                face = d.geom_xmat[a._blade].reshape(3, 3)
                coords.append(float(pos[2]+OFFSET*face[2, 0]))
                inclinations.append(float(np.rad2deg(np.arccos(np.clip(face[2, 2], -1., 1.)))))
                force.append(d.actuator_force[:5].copy())
                rate.append(d.qvel[a._joint_velocity[:5]].copy())
                held.append(d.qpos[a._joint_position[:5]].copy())
                gaps.append(min((x[2] for x in station.guard.distances(d, update=False)), default=.01))
    size = mesh*n
    vel = np.diff(coords[-size-1:])/m.opt.timestep
    sample = np.arange(1, mesh+1)/mesh
    speed = grade(vel, solution, n, sample)
    times = (np.arange(n)[:, None]+sample).ravel()
    phases = window(times, solution['phase'], n)
    diff = abs(np.asarray(coords[-size:])-coords[:-size])
    return dict(**speed, max_angle=max(inclinations), angle_window=float(np.max(inclinations[-size:], where=phases, initial=0.)),
                min_gap=min(gaps), max_force=abs(np.array(force)).max(0).tolist(),
                max_speed=abs(np.array(rate)).max(0).tolist(), convergence=float(diff.max()),
                max_displacement_counts=(abs(np.array(held)-q).max(0)/TICK).tolist())


def main():
    import cv2
    from . import paired_lift_prefix, release_learning, cross_axis, desk_marks
    cv2.setNumThreads(1)
    files = [ROOT/'PROTOCOL.md', SOURCE/'results.json', PREFIX, POSES, arm_profile.PRIOR, Path(__file__),
             *(Path(t.__file__) for t in (arm_profile, arm_profile.logs, cross_axis, desk_marks, setup,
                                          view, lever, cycle))]
    data = json.loads(gzip.decompress(POSES.read_bytes()))
    study = json.loads((SOURCE/'results.json').read_bytes())
    trials = [r for r in json.loads(PREFIX.read_bytes())['rows'] if r['offer'] == 0]
    station = setup.Station()
    taps, source = desk()
    rows = []
    for g, (table, trial) in enumerate(zip(study['rows'], trials, strict=True)):
        assert table['seed'] == trial['seed']
        best = max(table['results'], key=lambda s: s['window']['best']/s['need'])
        n, solution = best['period'], best['window']
        pose = data['rows'][best['index']]
        q = np.array(pose['q'])
        height = .026+9.81*(n/60)**2/2
        optics = {key: images(station, data['cameras'][g], z, height, trial['seed'])
                  for key, z in [('ready', setup.READY), ('candidate', q)]}
        actual = replay(station, q, solution)
        prediction = estimate(np.asarray(trial['params']), n, solution, pose['lever'], taps)
        rows.append(dict(seed=trial['seed'], index=best['index'], period=n, need=best['need'],
                         nominal=solution['best'], optics=optics, arm=actual, prediction=prediction))
        print(trial['seed'], n, best['need'], actual, prediction['58'], release_learning.cpu(), flush=True)
    station.arena.close()
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows, source=source, pins=paired_lift_prefix.pins(files), cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
