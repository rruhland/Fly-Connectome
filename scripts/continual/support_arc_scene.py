"""CL1982. Controlled offline optical stresses, kept outside the public observer."""
from dataclasses import replace
from hashlib import sha256
from time import process_time

import numpy as np

from . import support_arc_pilot as pilot
from .support_arc_pilot import render, field, observer

SEED = 198202
POSITIVE = ("drop", "oblique", "vertical")
NEGATIVE = ("still", "carry", "copy", "shelf", "rear", "line")
MODES = ("strict", "paired", "cross", "side", "arc", "late", "checked")


def body(seed, index, group, extra, *, reach=False):
    source = field.d.draw(np.random.default_rng(seed+index), 1, 60, group).params[0]
    p = source.copy()
    # Fixed-world camera offset for the additional reference from CL1978.
    if reach:
        p[1:4] = np.deg2rad([-10., -30., 40.])
    p[117] += extra
    # Augment tipward drift to test the direction in the public R8 traces.
    if index % 2:
        p[108] = np.deg2rad(3.4+.60*(index%4))
    return field.c.stationary(p, p[115:118], p[118:121], p[138:141])


def pair(seed, index, *, reach=False, loss=False, varied=True):
    cam = field.cam
    rng = np.random.default_rng(seed+400+index)
    u = rng.uniform
    rig = cam.optics.Rig()
    side, wrist = cam.SIDE, cam.WRIST
    if varied:
        near = index%4 in (0, 3)
        at = np.array((u(.453, .487) if near else u(.514, .552),
                       u(-.058, -.006), u(.143, .168)))
        if reach:
            at -= [.0011037680238024778, .06540696265208079, -.020743891360265998]
        rig = replace(rig, table_at=tuple(at), table_f=u(521., 588.),
                      table_aim=(-1., u(-.044, .044), u(-.103, -.060)),
                      wrist_aim=(u(-.05, .05), 1., u(.42, .54)),
                      wrist_f=u(226., 264.))
        def clock(base, p):
            return replace(base, period_s=u(.031, .041), age_s=u(.034, .056),
                           shutter_s=u(.019, .032), quality=int(rng.integers(78, 92)),
                           gain=u(.76, 1.0), drop_probability=p if loss else 0.)
        side, wrist = clock(cam.SIDE, .06), clock(cam.WRIST, .08)
    return cam.Cameras(100*seed+index, mode="mjpg", rig=rig, side=side, wrist=wrist)


class View(render.Render):
    """Use the same raw exposure, detector and delivery as CL1965."""
    def __init__(self, camera, seed, case, angle=None):
        super().__init__(camera, seed, case)
        self.angle = angle

    def step(self, samples):
        left, right = self.pair._streams
        if self.images is None:
            initial = field.cam.geometry(np.atleast_2d(samples)[0])
            for sensor in (left, right):
                case = "drop" if self.case == "vertical" else self.case
                hand = render.Hand(initial.ball, self.seed, case)
                if self.case == "vertical":
                    # The opening is a small part of the withdrawal here.
                    hand.open_speed = .045
                    hand.lift = 1.3
                if self.angle is not None:
                    hand.axis = np.array([np.sin(self.angle), np.cos(self.angle), 0.])
                sensor.full = render._Exposure(sensor.full, sensor.cfg, hand, initial)
            self.images = False  # Initial streams are already constructed.
        return super().step(samples)


def digest(images):
    value = sha256()
    for x in (*images.side, *images.wrist):
        value.update(repr((x.stamp, x.processed)).encode())
        value.update(x.bgr)
    return value.hexdigest()


def passive(params, view, steps=13):
    world = field.c.Court(params)
    data = world.start
    watch = observer.Gate()
    rows, times, stamps, hashes = [], [], [], []
    lead = None
    for k in range(steps):
        frames = view.step(data)
        now = float(data[-1, field.c.TIME])
        t = process_time()
        _, flags, info = watch.read(now, view.blade, frames, view.images)
        times.append(1.e3*(process_time()-t))
        marks = [dict(stamp=f.stamp, radius=f.ball[2] if f.ball else None, face=f.face is not None,
                      wrist=f.wrist is not None) for f in frames]
        stamps.extend(marks)
        hashes.append(digest(view.images))
        rows.append(dict(flags=flags, info=pilot.encode_info(info)))
        data = world.step(np.zeros((1, 5)), dense=True)[0]
        ids = np.flatnonzero(data[:, field.c.CLOSING]>0)
        if lead is None and len(ids):
            lead = float(data[ids[0], 0])
    first = {mode: next((k for k, r in enumerate(rows) if r["flags"][mode]), None) for mode in MODES}
    return dict(first=first, rows=rows, stamps=stamps, hashes=hashes, deadline=lead,
                registered=view.blade is not None, time_ms=times)


def run():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = []
    for i in range(6):
        for extra in (0., .040):
            p = body(SEED, i, "desk", extra)
            cases = (*POSITIVE, *NEGATIVE) if not extra else (*POSITIVE, "line")
            for case in cases:
                view = View(pair(SEED, i), 100*SEED+i, case)
                r = passive(p, view)
                rows.append(dict(index=i, case=case, extra=extra, **r))
                print(i, extra, case, [r["first"][k] for k in MODES], round(process_time()-start, 2),
                      flush=True)
    pilot.store("contrast", dict(rows=rows, cpu=process_time()-start))


if __name__ == "__main__":
    run()
