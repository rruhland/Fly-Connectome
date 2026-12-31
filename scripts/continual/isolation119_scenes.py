"""Synthetic counterexamples for CL2119. Keep all rendering on the grading side."""
from dataclasses import replace
from math import cos, sin, sqrt

import numpy as np

from .isolation119_trials import hand, public, source, wait, write

im = hand.images
cam, dc = im.cam, im.dc
FREE = ("open", "follow")
VISIBLE = ("pinch", "glove", "stem")
SCENES = (*FREE, *VISIBLE, "unseen")
# BGR. Include a blue glove and cool and warm hands. Never given to the observer.
PALETTE = ((67, 97, 138), (119, 146, 193), (180, 115, 39), (63, 71, 87),
           (110, 127, 153), (128, 168, 219), (88, 116, 171), (155, 142, 132))


class Presentation:
    def __init__(self, initial, j, scene):
        self.center = initial.ball
        self.scene = scene
        self.color = PALETTE[j] if scene != "glove" else (158, 160, 162)
        self.light = tuple(min(255, v+10) for v in self.color)
        self.ball = (13+j, 114+4*j, 251-j)
        yaw = (0., .65, -1.38, -.41, 1.16, -.12, 1.48, -.89)[j]
        self.axis = np.array([sin(yaw), cos(yaw), 0.])
        self.tangent = np.array([cos(yaw), -sin(yaw), 0.])
        self.tilt = (.15, -.45, .29, .12, .56, -.22, -.60, -.02)[j]
        self.r = (.0075, .009, .010, .008, .0085, .007, .0095, .009)[j]
        self.dr = -.020+.006*j
        # Fingertips remain above the paddle. The motion has bounded
        # acceleration, a rapid turn at the minimum, then braking to rest.
        self.depth = float(initial.ball[2]-initial.base[2]) - (.040+(j % 3)*.008)
        self.down = 9.0+(j % 4)
        self.brake = (29., 22., 36., 42., 38., 26., 33., 44.)[j]
        self.peak = sqrt(2*self.depth/(1/self.down+1/self.brake))
        self.turn = self.peak*(1/self.down+1/self.brake)
        self.withdraw = .72*self.peak
        self.stem = (.004, .0035, .002, .0025, .002, .003, .004, .0025)[j]
        self.opening = .25+.04*(j % 5)
        self.pace = .45+.05*j

    def position(self, t):
        t = max(0., t)
        if t < self.turn:
            d = im._travel(t, self.down, self.brake, self.peak)
        else:
            d = self.depth-im._travel(t-self.turn, self.brake, 13., self.withdraw)
        return self.center - d*dc.UP + [0., self.dr*d/self.depth, 0.]

    def paint(self, image, lens, rig, frame, t):
        import cv2
        dc.paint(image, lens, rig, replace(frame, ball=None))
        t = max(0., t)
        moved = self.position(t)
        ball = frame.ball if self.scene in FREE else moved
        closed = self.scene in ("pinch", "glove")
        opening = 0. if closed else im._travel(t, 16., 12., self.opening, .032)
        if closed:
            focus = ball
        elif self.scene == "follow":
            focus = self.center+self.pace*(moved-self.center)
        else:
            focus = self.center+dc.UP*im._travel(t-.035, 7., 8., .75, .14)
        layers = []
        def segment(a, b, r, color):
            # Perspective polygon hull of two circular ends, ordered at
            # the distal end. A silhouette model without soft tissue.
            ends = [lens.sphere(z, r) for z in (a, b)]
            if all(z is not None for z in ends):
                hull = cv2.convexHull(np.rint(np.vstack(ends)).astype(np.int32))
                layers.append((float((a-lens.eye) @ lens.axes[2]), hull, color))

        if self.scene == "stem":
            a = ball-np.array([.020+self.stem, 0., 0.])
            segment(a, a+[-.125, 0., .006], self.stem, (111, 84, 79))
        layers.append((float((ball-lens.eye) @ lens.axes[2]), lens.sphere(ball), self.ball))
        high = focus+.103*dc.UP+.080*self.tilt*self.tangent
        for sign in (-1., 1.):
            tip = focus+sign*(.020+self.r+opening)*self.axis
            knuckle = focus+sign*(.033+.65*opening)*self.axis+.047*dc.UP
            knuckle += .045*self.tilt*self.tangent
            root = high+.028*sign*self.axis
            segment(tip, knuckle, self.r, self.light)
            segment(knuckle, root, 1.16*self.r, self.color)
        segment(high-.024*self.axis, high+.024*self.axis, .027, self.color)
        for _, shape, color in sorted(layers, key=lambda v: -v[0]):
            dc.polygon(image, shape, color)


class Lighting(im._Exposure):
    def image(self, stamp, sample):
        # A slowly varying illumination on top of the installation gain.
        self.sensor = replace(self.sensor, gain=self.cfg.gain*(1.+.06*sin(stamp*23.)))
        return super().image(stamp, sample)


class Offer:
    def __init__(self, j, h, scene):
        self.j, self.scene, self.presentation = j, scene, None
        seed = 2119000+h+j
        rng = np.random.default_rng(seed)
        shift = rng.uniform(-.012, .012)
        rig = dc.Rig(table_at=(.49+shift, -.043-shift, .152+shift),
                     table_f=rng.uniform(530., 595.), wrist_f=rng.uniform(225., 265.),
                     wrist_aim=(shift*4., 1., rng.uniform(.425, .525)))
        def sensor(c):
            shutter = (.026, .016, .030, .018, .031, .023, .026, .021)[j]
            gain = (.92, .86, .84, 1., .81, .93, .97, .69)[j]
            return replace(c, period_s=.048 if j in (2, 7) else .032, jitter_s=.00075,
                           age_s=rng.uniform(.030, .050), shutter_s=shutter, gain=gain,
                           quality=76+j*2, drop_probability=.04 if j in (4, 7) else 0.)
        self.pair = cam.Cameras(seed, mode="mjpg", rig=rig,
                                side=sensor(replace(cam.SIDE, process_s=.00481)),
                                wrist=sensor(cam.WRIST))
        import cv2
        for stream in self.pair._streams:
            wall = stream.full.background
            noise = rng.normal(0., 4.+2*(j % 4), (28, 38)).astype(np.float32)
            wave = cv2.resize(noise, wall.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            stream.full.background = np.clip(wall+wave[:, :, None], 0, 255).astype(np.uint8)

    def step(self, samples):
        if self.presentation is None:
            first = cam.geometry(samples[0])
            self.presentation = Presentation(first, self.j, self.scene)
            for s in self.pair._streams:
                s.full = Lighting(s.full, s.cfg, self.presentation, first)
        frames = self.pair.step(samples)
        self.blade = self.pair.blade
        return frames


def varied(observer=public.Observer):
    for h in (0, 160):
        p, k, _, cfg = source.source(0, h)
        for scene in SCENES:
            for j, x in enumerate(p):
                camera = Offer(j, h, scene)
                row = wait(x, k, camera, cfg, scene in FREE, observer)
                grip = camera.presentation
                yield dict(row, height=h, scene=scene, j=j, peak=grip.peak, reversal=grip.turn)


if __name__ == "__main__":
    write("varied", varied())
