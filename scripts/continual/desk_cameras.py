"""Offline desk camera pair. Only timestamped detections cross to the player."""
from dataclasses import dataclass
import math
import numpy as np

RADIUS = .020
PADDLE = .076
UP = np.array([0., 0., 1.])


def unit(x):
    return x/np.linalg.norm(x)


def oscillator():
    """Effective step response from Desk 58. The physical source is unknown."""
    # First overshoot and a second ordinate 96 ms later fix the decay ratio
    # and the first plausible damped frequency. Assume no higher missed cycles.
    decay = -math.log(11.3/24.5)/math.pi
    lo, hi = 0., math.pi
    for _ in range(50):
        x = (lo+hi)*.5
        relative = math.exp(-decay*x)*(math.cos(x)+decay*math.sin(x))
        if relative > 1-11.8/11.3:
            lo = x
        else:
            hi = x
    omega = (lo+hi)/(.096*2)
    return omega, omega*decay


@dataclass
class Flex:
    """An inertial mode coupled to measured base motion, separate from encoders."""
    omega: float
    decay: float
    offset: float = 0.
    speed: float = 0.

    def advance(self, dt, base_speed):
        if dt <= 0:
            raise ValueError('Nonpositive movement interval')
        w, d, x, v = self.omega, self.decay, self.offset, self.speed-base_speed
        f = math.exp(-d*dt)
        c, s = f*math.cos(w*dt), f*math.sin(w*dt)/w
        self.offset = (c+d*s)*x+s*v
        self.speed = base_speed+(c-d*s)*v-s*(w*w+d*d)*x
        return self.offset


@dataclass(frozen=True)
class Frame:
    """Renderer input in metres. Orientation columns are across, forward and up."""
    ball: np.ndarray | None
    base: np.ndarray
    rotation: np.ndarray
    fingers: np.ndarray | None = None
    flex: float = 0.


@dataclass(frozen=True)
class Lens:
    eye: np.ndarray
    axes: np.ndarray
    focal: float
    width: int
    height: int

    def project(self, points):
        v = (np.asarray(points)-self.eye) @ self.axes.T
        if np.min(v[..., 2]) <= .002:
            return None
        return v[..., :2]*(self.focal/v[..., 2:]) + np.array([self.width-1, self.height-1])*.5

    def sphere(self, center, radius=RADIUS):
        # Project the visible tangent circle, including off-axis enlargement.
        v = center-self.eye
        if v @ self.axes[2] <= radius+.002:
            return None
        k = radius**2/(v @ v)
        rim = center-k*v
        a = unit(np.cross(v, self.axes[1]))
        b = unit(np.cross(v, a))
        return self.project(rim+radius*math.sqrt(1-k)*(CIRCLE @ np.stack((a, b))))


def lens(eye, forward, up, focal, wrist):
    z = unit(forward)
    x = unit(np.cross(z, up))
    return Lens(np.asarray(eye), np.stack((x, np.cross(z, x), z)), focal,
                480 if wrist else 640, 640 if wrist else 480)


theta = np.arange(64)*math.pi/32
CIRCLE = np.stack((np.cos(theta), np.sin(theta)), axis=1)


@dataclass(frozen=True)
class Rig:
    # All extrinsics and focal lengths below are simulation assumptions.
    table_at: tuple = (.49, -.043, .152)
    table_aim: tuple = (-1., 0., -.079)
    table_f: float = 565.
    wrist_at: tuple = (0., -.190, .042)
    wrist_aim: tuple = (0., 1., .47)
    wrist_f: float = 245.
    pitch_gain: float = .40
    blade_gain: float = .65
    mount_gain: float = .18

    def table(self):
        return lens(self.table_at, np.asarray(self.table_aim), UP, self.table_f, False)

    def wrist(self, frame):
        # Rigid attachment in the moving gripper frame, plus optional mount flex.
        r = frame.rotation
        eye = frame.base+r @ self.wrist_at+self.mount_gain*frame.flex*r[:, 2]
        aim = r @ self.wrist_aim+self.pitch_gain*frame.flex/.19*r[:, 2]
        return lens(eye, aim, r[:, 2], self.wrist_f, True)

    def face(self, frame):
        r = frame.rotation
        return frame.base+self.blade_gain*frame.flex*r[:, 2]


@dataclass(frozen=True)
class Sensor:
    shutter: float = .031
    age: float = .040  # exposure midpoint to host receipt, including transport
    gain: float = .92
    quality: int = 86
    samples: int = 11

    def exposure(self, stamp):
        if self.shutter < 0 or self.age < self.shutter/2 or self.samples < 1:
            raise ValueError('Image requires future samples')
        offsets = (np.arange(self.samples)+.5)/self.samples-.5
        return stamp-self.age+self.shutter*offsets


def background(wrist):
    import cv2
    if wrist:
        img = np.full((640, 480, 3), (162, 160, 161), np.uint8)
        cv2.rectangle(img, (0, 400), (479, 639), (99, 116, 129), -1)
        cv2.rectangle(img, (11, 55), (88, 331), (124, 130, 129), -1)
    else:
        img = np.full((480, 640, 3), (161, 166, 168), np.uint8)
        cv2.rectangle(img, (425, 0), (639, 326), (113, 64, 30), -1)
        for y in range(33, 320, 16):
            cv2.line(img, (460, y), (610, y), (209, 204, 196), 2)
        cv2.rectangle(img, (0, 413), (639, 479), (99, 116, 129), -1)
        cv2.circle(img, (568, 52), 17, (239, 244, 241), -1)
    return img


def polygon(image, points, color):
    import cv2
    if points is not None:
        cv2.fillConvexPoly(image, np.rint(points).astype(np.int32), color, cv2.LINE_AA)


def paint(image, camera, rig, frame):
    import cv2
    center, r = rig.face(frame), frame.rotation
    outer = center+PADDLE*CIRCLE @ r[:, :2].T
    top = camera.project(outer+.006*r[:, 2])
    bottom = camera.project(outer-.006*r[:, 2])
    if top is not None and bottom is not None:
        handle = camera.project(center+np.array([[0., -.065, 0.], [0., -.19, 0.]]) @ r.T)
        if handle is not None:
            cv2.line(image, *np.rint(handle).astype(np.int32), (87, 117, 143), 16)
        edge = cv2.convexHull(np.rint(np.vstack((top, bottom))).astype(np.int32))
        polygon(image, edge, (17, 21, 185))
        polygon(image, top, (26, 26, 28))
    if frame.fingers is not None:
        for side in (-1., 1.):
            p = frame.fingers + np.array([.001, side*.024, .006])
            fingers = [camera.sphere(p+UP*z, .009) for z in (0., .084)]
            if all(v is not None for v in fingers):
                coords = np.rint(np.vstack(fingers)).astype(np.int32)
                polygon(image, cv2.convexHull(coords), (108, 126, 154))
    if frame.ball is not None:
        polygon(image, camera.sphere(frame.ball), (15, 126, 248))


class Stream:
    """Render causal exposure samples, encode at sensor orientation, then detect."""
    def __init__(self, rig, sensor, wrist, seed):
        from .desk_marks import LightTrack, PersistentStreak
        self.rig, self.sensor, self.wrist = rig, sensor, wrist
        self.track = LightTrack() if wrist else PersistentStreak()
        self.background = background(wrist)
        self.noise = np.random.default_rng(seed).normal(0., 3., self.background.shape[:2]).astype(np.int16)
        self.index = 0
        self.last = -math.inf

    def image(self, stamp, sample):
        import cv2
        total = np.zeros(self.background.shape, np.float32)
        for t in self.sensor.exposure(stamp):
            frame = sample(float(t))
            camera = self.rig.wrist(frame) if self.wrist else self.rig.table()
            im = self.background.copy()
            paint(im, camera, self.rig, frame)
            cv2.accumulate(im, total)
        total *= self.sensor.gain/self.sensor.samples
        frame = cv2.convertScaleAbs(total)
        noise = np.roll(self.noise, 23*self.index, axis=0)
        frame = cv2.add(frame, cv2.merge([noise]*3), dtype=cv2.CV_8U)
        frame = cv2.GaussianBlur(frame, (5, 5), 1.15)
        raw = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if self.wrist else frame
        assert raw.shape == (480, 640, 3)
        ok, packet = cv2.imencode('.jpg', raw, [cv2.IMWRITE_JPEG_QUALITY, self.sensor.quality])
        if not ok:
            raise ValueError('MJPG encode failed')
        sensed = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        return cv2.rotate(sensed, cv2.ROTATE_90_COUNTERCLOCKWISE) if self.wrist else sensed

    def read(self, stamp, sample):
        from .desk_marks import black_face, small_recovery
        if stamp <= self.last:
            raise ValueError('Repeated image timestamp')
        self.last = stamp
        image = self.image(stamp, sample)
        self.index += 1
        ball = self.track.locate(stamp, image)
        face = None
        if not self.wrist:
            if ball is None:
                ball = small_recovery(self.track, stamp, image)
            center, shape = black_face(image)
            if center is not None:
                face = [*center, float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))]
        return dict(stamp=stamp, ball=ball, face=face)
