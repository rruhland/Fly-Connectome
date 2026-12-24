"""CL901. Positive and negative visual offers, with no motor connected."""
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import empty_memory as learn, release_identity_images as challenges
from . import flight_lessons_score as audit, scene_vertical as scene, separation

ROOT = Path('artifacts/cl901_empty_memory')
KINDS = ('drop', 'retreat', 'carry', 'gravity', 'hidden', 'near', 'swap30')
ROLES = ('original', 'same', 'other')


def capture(rig, sensor, seed, sample, shift):
    stream = scene.OPTICS.Stream(rig, sensor, False, seed+100000)
    # Empty room at an earlier time. Fresh sensor noise, with small mount
    # displacement modeled by shifting the decoded reference between phases.
    image = stream.image(-1., lambda t:replace(sample(t), ball=None, fingers=None))
    return np.roll(image, shift, axis=(0, 1))


def trial(i, kind, model):
    seed, room = 90101+i, 9010+6*i
    camera, mode = (i+i//4)%4, ('roll', 'slow')[i%2]
    gray, color = bool(i&2), bool(i&4)
    shift = (2, -2) if (i+i//2)%2 else (0, 0)
    optics, wall, polygon = scene.OPTICS, scene.wall, scene.OPTICS.polygon

    def backdrop(lens, room):
        base = wall(lens, room)
        if not color:
            return base
        return np.stack((base[:, :, 0], wall(lens, room+1)[:, :, 1], wall(lens, room+2)[:, :, 2]), axis=2)

    def paint(image, points, rgb):
        if gray and rgb == (108, 126, 154):
            rgb = (129, 129, 129)
        polygon(image, points, rgb)

    offer = challenges.Offer(seed, kind)
    angles = (11., -8., 5., -13.)
    with patch.object(scene, 'wall', backdrop), patch.object(optics, 'polygon', paint):
        with scene.view(camera, room+3, angles):
            rig, sensor = scene.sim.motor.prior.rig_for(mode, True)
            other = capture(rig, sensor, seed, offer.sample, shift)
        with scene.view(camera, room, angles):
            rig, sensor = scene.sim.motor.prior.rig_for(mode, True)
            offer.rig = rig
            same = capture(rig, sensor, seed, offer.sample, shift)
            stream = separation.Images(rig, sensor, seed, model)
            actors = [learn.Observe(x) for x in (None, same, other)]
            for j in range(-15, 15):
                for row, wrist in stream.read(j/30, offer.sample, offer.overlay):
                    for actor in actors:
                        actor.observe(row, wrist, j/30)
    return dict(seed=seed, gray=gray, color=color, shift=shift, camera=camera,
                mode=mode, kind=kind, deadline=offer.deadline(kind),
                roles={k:a.result() for k,a in zip(ROLES, actors, strict=True)})


def run(slot):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = scene.sim.play.desk.residual.fit(scene.sim.play.desk.residual.pairs()[:4], False)
    files = {Path(m.__file__) for m in (learn, challenges, scene, separation, scene.OPTICS,
             learn.release_identity, learn.support_relock_play, challenges.identity_gap)}
    files.update((Path(__file__), ROOT/'PROTOCOL.md'))
    rows = []
    for i in range(slot, 12, 4):
        rows.extend(trial(i, k, model) for k in KINDS)
        print(i, process_time()-start, flush=True)
    d = dict(rows=rows, cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/f'views-{slot}.json.gz').write_bytes(gzip.compress(json.dumps(d, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    run(int(sys.argv[1]))
