"""CL864 development environments. All physical labels stay on the evaluator side."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import wrist_return as pair, wrist_evidence as optics

run, sim = pair.run, pair.sim
ROOT = Path('artifacts/cl864_body_diversity')
CAL = ROOT/'calibration.json.gz'
ROOMS = range(4)


def offers(g):
    for j in range(3):
        idx = 3*g+j
        key = dict(seed=86401+idx, sign=(0, 1, -1)[(j+2*g)%3], flex=g in (1, 3),
                   mode='slow' if g in (0, 2) else 'roll', swap=False)
        yield key, ((.72, .82)[(j+g)%2] if j != (g+2)%3 else None), (-2., 2., 0.)[(j+g)%3], j


def missing(t, seed):
    # Assumed host stamp intervals. Never condition on a future permission or collision.
    phase = (t-.35-.015*(seed%3)) % .90
    return t >= .35 and (phase < .074 or .315 <= phase < .475)


@contextmanager
def view(g):
    panel = run.panel
    with panel.scene.view((g+2)%4, 1900+g, ((-4., 5., 8., -7.)[g],)*4):
        old = sim.motor.prior.rig_for
        def rig_for(mode, flex):
            rig, sensor = old(mode, flex)
            return optics.shifted(rig, (-6., 7., 7., -6.)[g]), replace(
                sensor, age=(.045, .061, .058, .037)[g], shutter=(.028, .041, .037, .032)[g],
                gain=(.90, .87, .88, .92)[g])
        camera = sim.play.desk.optics
        class Masked(camera.Stream):
            def __init__(self, rig, sensor, wrist, seed):
                super().__init__(rig, sensor, wrist, seed)
                if wrist:
                    locate = self.track.locate
                    self.track.locate = lambda t, image: None if missing(t, seed) else locate(t, image)
        with patch.object(sim.motor.prior, 'rig_for', rig_for), patch.object(camera, 'Stream', Masked):
            yield


def collect():
    import cv2
    cv2.setNumThreads(1)
    body = run.panel.study.image.Body()
    model = json.loads(run.study.SOURCE.read_text())['model']
    out = []
    try:
        with sim.play.engine(run.SCRIPT) as engine:
            for g in ROOMS:
                with view(g):
                    for key, level, angle, j in offers(g):
                        seed = key['seed']
                        rig, sensor = sim.motor.prior.rig_for(key['mode'], key['flex'])
                        tilt = run.panel.study.image.trial(model, body, rig, sensor, angle, 1900+g,
                                                           seed+310000, 212., -.10)
                        prefix = run.panel.study.start(run.bind(engine, g, 'reset', []), key, tilt['estimate'])
                        with run.panel.study.ready.prepared(angle, level, prefix):
                            w = run.study.captures.desk.World(rig, seed, 'drop')
                            side, wrist = [run.study.captures.capture(w, rig, sensor, hand, seed+add)
                                           for hand, add in ((False, 410000), (True, 420000))]
                        q = np.asarray([r['encoder'] for r in prefix['prep']])/run.base.STEP
                        out.append(dict(seed=seed, tilt=tilt, origin=prefix['origin'],
                                        q=q.astype(int).tolist(), side=side, wrist=wrist))
                print('room', g, flush=True)
    finally:
        body.close()
    return dict(records=out, predictions=[run.study.infer([r])[0] for r in out])


def jobs(g):
    data = sim.play.read(CAL)
    for key, level, angle, j in offers(g):
        i = 3*g+j
        r = data['records'][i]
        assert r['seed'] == key['seed']
        yield (key, level, angle, j, r['tilt']['estimate']), (r, data['predictions'][i]['local'])


if __name__ == '__main__':
    start = process_time()
    sim.play.save(CAL, collect())
    print('CPU', process_time()-start)
