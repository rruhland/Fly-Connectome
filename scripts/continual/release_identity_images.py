"""CL816. Stationary, paired two-view challenges. No actuator or launcher imports."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import subprocess
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
from . import chroma_flank as previous, identity_gap, scene_vertical as scene, separation

ROOT = Path('artifacts/cl816_release_identity')
PIN = '0404752601bf29f8dd4b0d9c74c75bf4ee85b48d'
FRESH = ('drop', 'retreat', 'occluded', 'nudge', 'still', 'carry', 'gravity', 'hidden',
         'near', 'swap10', 'swap30', 'swap50', 'swap70', 'swap0')


class Offer(identity_gap.Combined):
    def __init__(self, seed, kind):
        self.nudge = .15 if kind == 'nudge' else 0.
        self.offset = int(kind[4:])/1000 if kind.startswith('swap') else 0.
        super().__init__(seed, 'drop' if self.nudge or kind.startswith('swap') else kind)

    def sample(self, t):
        frame = super().sample(t)
        if frame.ball is None or t <= 0 or not (self.nudge or self.offset):
            return frame
        extra = self.nudge*t+self.offset*min(1., t/.064)
        ball = frame.ball - scene.OPTICS.UP*extra
        return replace(frame, ball=ball if ball[2] >= .026 else None)

    def deadline(self, kind):
        if self.release is None or kind.startswith('swap'):
            return None
        v = self.nudge
        return float((sqrt(v*v+2*9.81*(self.start[2]-.026))-v)/9.81)


def generate(seed, kind, model, expected=None):
    """Keep scene assignments separate from delivery-ordered public marks."""
    index = seed-81601
    if expected is not None:
        camera, color, gray, mode, room = 1, True, True, 'slow', 8123
    else:
        camera = (index+index//4) % 4
        color, gray = bool(index & 2), bool(index & 4)
        mode, room = ('roll', 'slow')[index % 2], 8160 + 3*index
    wall, polygon = scene.wall, scene.OPTICS.polygon

    def backdrop(lens, room):
        base = wall(lens, room)
        if not color:
            return base
        return np.stack((base[:, :, 0], wall(lens, room+1)[:, :, 1], wall(lens, room+2)[:, :, 2]), axis=2)

    def paint(image, points, rgb):
        if gray and rgb == (108, 126, 154):
            rgb = (129, 129, 129)
        polygon(image, points, rgb)

    offer = Offer(seed, kind)
    digests = [sha256(), sha256()]
    counts = [0, 0]

    def overlay(k, t, image):
        offer.overlay(k, t, image)
        digests[k].update(image.tobytes())
        counts[k] += 1

    trace = []
    with scene.view(camera, room), patch.object(scene, 'wall', backdrop), \
            patch.object(scene.OPTICS, 'polygon', paint), patch.object(scene.OPTICS, 'paint', offer.paint(scene.OPTICS.paint)):
        rig, sensor = scene.sim.motor.prior.rig_for(mode, True)
        offer.rig = rig
        stream = separation.Images(rig, sensor, seed, model)
        guard = previous.Guard(separation.Flank)
        for i in range(-15, 15):
            for row, wrist in stream.read(i/30, offer.sample, overlay):
                prior = guard.guard.gap.lock
                gate = guard.observe(row, wrist, i/30)
                lock = guard.guard.gap.lock
                trace.append(dict(gate=gate, ball=row['ball'], face=row['face'], wrist=wrist,
                                  new_lock=lock if lock is not prior else None))
    if expected is not None:
        assert guard.record() == expected['original'] and len(trace) == expected['frames']
    return dict(seed=seed, kind=kind, color=color, gray=gray, mode=mode, camera=camera, room=room,
                deadline=offer.deadline(kind), digests=[d.hexdigest() for d in digests], counts=counts, trace=trace)


def main():
    import cv2
    cv2.setNumThreads(1)
    start, elapsed = process_time(), perf_counter()
    data = subprocess.check_output(['git', 'show', f'{PIN}:{previous.ROOT}/receipts.json.gz'])
    model = scene.sim.play.desk.residual.fit(scene.sim.play.desk.residual.pairs()[:4], False)
    known = [generate(81202, r['kind'], model, r) for r in json.loads(gzip.decompress(data))['fresh']
             if r['seed'] == 81202 and r['color'] and r['gray']]
    assert len(known) == 8
    print('Reference', process_time()-start, flush=True)
    fresh = []
    for seed in range(81601, 81609):
        cases = [generate(seed, kind, model) for kind in FRESH]
        assert cases[0]['digests'] == cases[-1]['digests']
        assert cases[0]['trace'] == cases[-1]['trace']
        assert all(all(a != b for a, b in zip(r['digests'], cases[0]['digests'], strict=True))
                   for r in cases[8:-1])
        fresh.extend(cases)
        print(seed, process_time()-start, flush=True)
    inputs = dict(pin=PIN, original_hash=sha256(data).hexdigest(), known=known, fresh=fresh)
    raw = (json.dumps(inputs, allow_nan=False, separators=(',', ':'))+'\n').encode()
    (ROOT/'marks.json.gz').write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    print('CPU', process_time()-start, 'wall', perf_counter()-elapsed)


if __name__ == '__main__':
    main()
