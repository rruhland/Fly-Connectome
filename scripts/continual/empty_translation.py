"""CL896. Match encoder motion with side image displacement before release."""
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
from time import process_time

import numpy as np

from . import desk_cameras as camera, flexible_desk, scene_vertical, unseen_mount
from . import static_ambiguity, drift_views, visual_level, flight_lessons_score as audit

ROOT = Path('artifacts/cl896_empty_translation')
SCRIPT = Path(__file__).with_suffix('.cjs')
MODES = ('vertical', 'parallel')


@lru_cache(None)
def motion(mode, sign):
    return json.loads(subprocess.check_output(['node', str(SCRIPT), mode, str(sign)]))


def cost(data):
    q, u = [np.array([r[k] for r in data['trace']]) for k in ('measured', 'issued')]
    v = np.diff(q, axis=0)*30
    speed = np.linalg.norm(v, axis=1)
    tail = q[-25:]-q[-1]
    return dict(seconds=len(q)/30, command=float(np.linalg.norm(np.diff(u, axis=0), axis=1).sum()),
                travel=float(speed.sum()/30), peak=float(speed.max()), hold=float(np.abs(tail).max()),
                final=float(abs(q[-1]).max()), peak_step=float(abs(np.diff(u, axis=0)).max()),
                jerk_per_speed=float(np.linalg.norm(np.diff(v, n=2, axis=0), axis=1).mean()*900/speed.mean()))


def configuration(i, panel):
    seed = 896000+i
    rng = np.random.default_rng(seed)
    a = rng.uniform
    roll = a(-13., 13.)
    depth = a(.46, .56)
    if panel == 'wide':
        roll = (1 if i%2 else -1)*a(15., 20.)
        depth = a(.405, .445) if i%4 < 2 else a(.58, .63)
    right = a(-.05, .05)
    center = (depth, right, a(.145, .186))
    aim = (-1., -right/depth+a(-.04, .04), -.11+a(-.04, .04))
    focal = a(505., 565.)
    sensor = camera.Sensor(age=a(.039, .063), quality=int(a(75, 93)), gain=a(.82, .99))
    angle = a(-3., 3.)
    displacement = np.zeros(3)
    if panel in ('shifted', 'wide') or (panel == 'practice' and i%2):
        offset = np.array([0., .092, 0.])
        displacement = (unseen_mount.rotation(angle)@offset-offset)+[0., a(-.015, .015), a(-.006, .006)]
    rig = camera.Rig(table_at=center, table_aim=aim, table_f=focal, blade_gain=.65 if i%2 else 0.)
    lens = drift_views.roll(rig.table(), roll)
    if panel.startswith('ambiguous'):
        seed, angle = 80601, (2. if panel == 'ambiguous_a' else -2.)
        rig, sensor = camera.Rig(), camera.Sensor()
        lens = static_ambiguity.rotate_lens(rig.table(), unseen_mount.rotation(angle-2.))
        displacement = np.zeros(3)
    class View(camera.Rig):
        def table(self):
            return lens
    return seed, View(**vars(rig)), sensor, angle, displacement


def record(i, panel, mode):
    from .desk_marks import black_face
    seed, rig, sensor, angle, offset = configuration(i, panel)
    sign = (0, -1, 1)[i%3]
    move = motion(mode, sign)
    world = flexible_desk.World(rig, seed, 'empty')
    world.times[0] = -6.
    n = len(move['trace'])
    for j, row in enumerate(move['trace']):
        world.advance(j-n, row['steps'])
    stream = camera.Stream(rig, sensor, False, seed)
    if not panel.startswith('ambiguous'):
        stream.background = scene_vertical.wall(rig.table(), seed)
    rotation = unseen_mount.rotation(angle)

    def sample(t):
        f = world.sample(t)
        return replace(f, base=f.base+f.rotation@offset, rotation=f.rotation@rotation,
                       fingers=None, ball=None)

    views = []
    for stop in move['hold']:
        rows = []
        for j in range(5):
            stamp = (stop-n-5+j)/30
            image = stream.image(stamp, sample)
            stream.index += 1
            center, shape = black_face(image)
            if shape is not None:
                slope = visual_level.ellipse(shape)
                if slope is not None:
                    rows.append([stamp, *center, slope, *np.sqrt(np.linalg.eigvalsh(shape))])
        views.append(rows)
    return dict(seed=seed, panel=panel, mode=mode, angle=angle, sign=sign, views=views,
                sensors=move['sensors'], offset=offset.tolist())


def cases():
    for name, begin, end in [('practice', 0, 48), ('nominal', 48, 72), ('shifted', 48, 72),
                              ('wide', 72, 84), ('ambiguous_a', 0, 1), ('ambiguous_b', 0, 1)]:
        for i in range(begin, end):
            for mode in MODES:
                yield i, name, mode


def paths():
    from . import desk_marks
    files = [ROOT/'PROTOCOL.md', SCRIPT, Path('artifacts/cl696_desk_response/results.json')]
    files += [SCRIPT.with_name(k+'.cjs') for k in ('recorded_motion', 'repeat_settling', 'drive_gain',
              'execution_memory', 'action_identity', 'delayed_contacts', 'causal_impact')]
    files += [Path(m.__file__) for m in (camera, flexible_desk, scene_vertical, unseen_mount,
              static_ambiguity, drift_views, visual_level, audit, desk_marks)]
    return [Path(__file__), *files]


def run(slot):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = []
    for j, args in enumerate(list(cases())[slot::4]):
        rows.append(record(*args))
        if j%10 == 0:
            print(slot, j, flush=True)
    pins = {str(f.resolve().relative_to(Path.cwd())):audit.digest(f) for f in paths()}
    data = dict(rows=rows, pins=pins, cpu=process_time()-start)
    (ROOT/f'views-{slot}.json').write_text(json.dumps(data, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(int(sys.argv[1]))
