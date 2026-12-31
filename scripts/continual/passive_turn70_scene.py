"""CL2070. Synthetic supported reversals. Hidden geometry for rendering only."""
from dataclasses import asdict
from hashlib import sha256
from math import sqrt
from pathlib import Path
from time import process_time

import numpy as np

from .passive_turn70_live import ROOT, LOCK, N, setup, old, archive
from .sight_play46 import review

render = setup.IMAGES
PATH = ROOT/"supports.json.gz"
BRAKING = {"pinch":32., "suspension":110.}


def descent(t, distance, brake):
    """Kinematic supported silhouette with continuous position and velocity."""
    g = 9.81
    t = max(0., t)
    approach = sqrt(2*distance/(g+g*g/brake))
    if t <= approach:
        return .5*g*t*t
    speed = g*approach
    since_low = t-approach-speed/brake
    upward = .67*speed
    if since_low <= upward/brake:
        return distance-.5*brake*since_low**2
    since_brake = min(since_low-upward/brake, upward/g)
    return distance-.5*upward**2/brake-since_brake*(upward-.5*g*since_brake)


class Support(render.Hand):
    def __init__(self, initial, seed, case):
        super().__init__(initial.ball, seed, "copy" if case == "pinch" else "drop")
        self.brake = BRAKING[case]
        normal = initial.rotation[:, 2]
        self.distance = ((self.center-initial.base)@normal-.034)/normal[2]
        assert self.distance > .08
        self.visible = case == "pinch"

    def scene(self, t, frame):
        former, tips = super().scene(t, frame)
        ball = self.center-render.dc.UP*descent(t, self.distance, self.brake)
        assert abs((ball[2]-self.center[2])) <= self.distance+1.e-12
        if self.visible:
            shift = ball-former
            tips = [(a+shift, b+shift, r) for a,b,r in tips]
        return ball, tips


def simulate(i, case):
    _,_,params,law = setup.body(i)
    start = setup.delivery.sim.Court(params[0], law).start[0]
    assert start[0] == 0. and start[18] == 0.
    initial = render.cam.geometry(start)
    camera = setup.sensor(i, 0, "mjpg", "drop")
    for stream in camera.pair._streams:
        hand = Support(initial, camera.seed, case)
        stream.full = render._Exposure(stream.full, stream.cfg, hand, initial)
    camera.images = False
    watch = old.scene.public.Observer()
    rows = []
    samples = start[None]
    for j in range(review.READS):
        frames = camera.step(samples)
        now = float(samples[-1,0])
        e = watch.read(now, camera.blade, frames, camera.images)
        rows.append(dict(time=now, frames=[asdict(f) for f in frames], blade=camera.blade,
                         evidence=e, hashes=review._digest(camera.images)))
        samples = np.repeat(start[None], 22, axis=0)
        samples[:,0] = (j*22+np.arange(1,23))/660.
    return dict(rows=rows, case=case, first=None)


def source():
    return sha256(b"".join(p.read_bytes() for p in (LOCK, ROOT/"OPPORTUNITY.md", Path(__file__)))).hexdigest()


def main():
    import cv2
    cv2.setNumThreads(1)
    if PATH.exists():
        assert archive.load(PATH)["source"] == source()
        return
    start = process_time()
    rows = [{k:simulate(i, k) for k in BRAKING} for i in range(N)]
    archive.save(PATH, dict(rows=rows, cpu=process_time()-start, source=source()))


if __name__ == "__main__":
    main()
