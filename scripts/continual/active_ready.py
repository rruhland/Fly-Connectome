"""CL898. Observe during a bounded, empty circuit. No real device access."""
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch
import numpy as np

from . import disk_score as score, crossed_desk as panel
from .disk_score import audit, job
from .crossed_desk import study, sim

ROOT = Path('artifacts/cl898_active_ready')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('broad', 'narrow', 'direct', 'zero', 'frozen')


def cases(g):
    for j in range(4):
        key = dict(seed=89801+4*g+j, sign=(-1, 0, 1)[(j+2*g)%3], flex=g >= 2,
                   mode='slow' if g%2 else 'roll', swap=False)
        level = (.70, .79, .83)[(j+2*g)%3] if j<3 else None
        yield key, level, (-2.5, 0., 2.5)[(j+g)%3], j


def view(g):
    return panel.scene.view(g, 8980+g, (8.5, -5.5, -10., 4.5))


@lru_cache(None)
def movement(sign):
    return json.loads(subprocess.check_output(['node', str(SCRIPT), 'capture', str(sign)]))


def advance(world, move):
    world.times[0] = -8.
    for i, r in enumerate(move['trace'], -45-len(move['trace'])):
        world.advance(i, r['steps'])


@contextmanager
def prepared(angle, level, prefix, sign):
    with study.ready.panel.mount(angle, level):
        class Continued(sim.play.desk.World):
            def __init__(self, *args):
                super().__init__(*args)
                advance(self, movement(sign))
                for i, r in enumerate(prefix['prep'], -45):
                    self.advance(i, r['steps'])
        with patch.object(sim.play.desk, 'World', Continued):
            yield


def capture(key, angle, level):
    from .desk_marks import black_face
    rig, sensor = sim.motor.prior.rig_for(key['mode'], key['flex'])
    stream = job.camera.Stream(rig, sensor, False, key['seed']+100000)
    move = movement(key['sign'])
    with prepared(angle, level, dict(prep=[]), key['sign']):
        world = sim.play.desk.World(rig, key['seed'], 'drop')
        views = []
        for stop in move['hold']:
            rows = []
            for j in range(5):
                stamp = (stop-len(move['trace'])-45-5+j)/30
                image = stream.image(stamp, lambda t:replace(world.sample(t), ball=None, fingers=None))
                stream.index += 1
                center, shape = black_face(image)
                if shape is not None:
                    slope = job.visual_level.ellipse(shape)
                    if slope is not None:
                        rows.append([stamp, *center, slope, *np.sqrt(np.linalg.eigvalsh(shape))])
            views.append(rows)
    return dict(sensors=move['sensors'], views=views)


def infer(record, models, prior):
    data = {}
    for mode, stages in [('vertical', [0, 1, 3, 5]), ('parallel', [0, 4, 2, 5])]:
        data[mode] = tuple([record[k][i] for i in stages] for k in ('views', 'sensors'))
    prediction = score.read(data, 'both', models, prior)
    return dict(prediction, frozen=prediction['broad'])


def collect():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    files = {Path(__file__), SCRIPT, ROOT/'PROTOCOL.md', Path(panel.__file__), Path(score.__file__),
             Path(score.learn.__file__), Path(study.__file__), *job.paths()}
    prior = audit.load(job.ROOT/'results.json', files)
    models = audit.load(score.ROOT/'results.json', files)['both']['models']
    records = []
    for g in range(4):
        with view(g):
            for key, level, angle, j in cases(g):
                r = capture(key, angle, level)
                pred = infer(r, models, prior)
                records.append(dict(seed=key['seed'], angle=angle, observed=r, prediction=pred))
    error = np.array([abs(r['angle']-r['prediction']['broad']) for r in records])
    costs = [job.cost(movement(k)) for k in (-1, 0, 1)]
    used = sum(r['prediction']['used'] for r in records)
    passed = bool(used>=15 and sum(error<=1)>=12 and error.mean()<1 and max(error)<=2 and
                  max(c['final'] for c in costs)<.1)
    print(used, passed, error, costs)
    output = dict(records=records, costs=costs, passed=passed, cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):audit.digest(f) for f in files})
    (ROOT/'observations.json').write_text(json.dumps(output, allow_nan=False)+'\n')


if __name__ == '__main__':
    collect()
