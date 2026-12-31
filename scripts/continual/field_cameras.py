"""CL1954. Causal camera pair for a single offline field_court lane.

Call step once on the start row and once per 22-row dense interval. Only the
returned Frame objects and the measured held blade belong in an Observation.
No devices, commands, learned policy or contact labels.
"""
from dataclasses import dataclass, replace
from math import hypot, isfinite, sqrt

import numpy as np

from . import desk_cameras as optics
from .field_receipts import Frame

# Least squares on normalized side gap and radius in Desk 65 attempts 51–54.
CLOSING = .19632809816206584


@dataclass(frozen=True, slots=True)
class Camera:
    """Times in seconds. Phase is the first host stamp after warmup begins."""

    period_s: float = .032
    jitter_s: float = .0002
    phase_s: float | None = None
    age_s: float = .040
    shutter_s: float = .031
    process_s: float = .0045
    skip_probability: float = .09   # add half a nominal period
    drop_probability: float = 0.     # no delivered exposure
    gain: float = .92
    quality: int = 86
    samples: int = 11
    noise_px: float = .3             # proxy only
    closing: float = CLOSING         # proxy side only

    def __post_init__(self):
        if (not all(map(isfinite, (self.period_s, self.jitter_s, self.age_s, self.shutter_s,
                                   self.process_s, self.gain, self.noise_px, self.closing)))
                or not 0 <= self.jitter_s < self.period_s or self.period_s-self.jitter_s < .001
                or self.phase_s is not None and not 0 <= self.phase_s < self.period_s
                or not 0 <= self.shutter_s/2 <= self.age_s or self.process_s < 0
                or not 0 <= self.skip_probability <= 1 or not 0 <= self.drop_probability <= 1
                or min(self.gain, self.noise_px, self.closing) < 0
                or type(self.quality) is not int or not 1 <= self.quality <= 100
                or type(self.samples) is not int or not 1 <= self.samples <= 256):
            raise ValueError("Invalid camera clock, exposure or image profile")


SIDE = Camera()
WRIST = Camera(process_s=.001)


def _rotation(n):
    # Same tangent basis as CL1293. n is already the tilted blade normal.
    a = optics.unit(np.array([n[2], 0., -n[0]]))
    return np.column_stack((a, np.cross(n, a), n))


def geometry(row):
    """Internal pose for the full renderer. Court flex is already in the face."""
    n, bend = row[9:12], row[18]
    return optics.Frame(row[12:15], row[6:9]-n*bend, _rotation(n), flex=bend)


def _visible(x, y, radius, width, height):
    return (2. < radius < 120. and 0 <= x < width and 0 <= y < height
            and min(x, y, width-1-x, height-1-y) > .60*radius)


def _sphere(x, y, z, f):
    # Bounds of the perspective silhouette of a sphere, before any clipping.
    r = optics.RADIUS
    if z <= r+.002:
        return None
    k = f/(z*z-r*r)
    return k*z*x, k*z*y, k*r*sqrt(x*x+y*y+z*z-r*r)


def _face(lens, centers, normals):
    # Perspective conic of the top surface. Use its center and major radius.
    q = (centers + .006*normals - lens.eye) @ lens.axes.T
    x, y, z = q.mean(axis=0)
    if z <= optics.PADDLE:
        return
    a, b, c = normals.mean(axis=0) @ lens.axes.T
    r = optics.PADDLE**2
    d = z*z - r*(1-c*c)
    u, v = (x*z+r*a*c)/d, (y*z+r*b*c)/d
    xx, yy = u*u-(x*x-r*(1-a*a))/d, v*v-(y*y-r*(1-b*b))/d
    xy = u*v-(x*y+r*a*b)/d
    rx = sqrt(max(0., xx))*lens.focal
    ry = sqrt(max(0., yy))*lens.focal
    radius = lens.focal*sqrt(max(0., (xx+yy+hypot(xx-yy, 2*xy))/2))
    px, py = u*lens.focal+319.5, v*lens.focal+239.5
    if (46 < rx <= radius < 177.5 and .1*rx < ry < .68*rx
            and rx+2 < px < 637-rx and ry+2 < py < 477-ry):
        return float(px), float(py), float(radius)


class _Stream:
    def __init__(self, cfg, wrist, rig, mode, seed):
        self.cfg, self.wrist, self.rig = cfg, wrist, rig
        self.rng = np.random.default_rng(seed)
        self.noise = np.random.default_rng(seed+1)
        self.sensor = optics.Sensor(cfg.shutter_s, cfg.age_s, cfg.gain, cfg.quality, cfg.samples)
        self.next = (self.rng.uniform(0., cfg.period_s) if cfg.phase_s is None else cfg.phase_s)
        self.last_gap = None
        self.full = optics.Stream(rig, self.sensor, wrist, seed+2) if mode == "mjpg" else None
        self.table = rig.table()
        self.offsets = optics.Sensor(cfg.shutter_s, cfg.age_s, samples=3).exposure(0.)

    def _circle(self, rows):
        if self.wrist:
            u, v, w = self.rig.wrist_at
            a, b, c = self.rig.wrist_aim
            focal = self.rig.wrist_f
            length = hypot(a, b)
            tx, ty = b/length, -a/length
            def wrist(row):
                # Work in the gripper basis, including the modeled mount bend.
                dx, dy, dz = row[12:15]-row[6:9]
                nx, ny, nz = row[9:12]
                h = hypot(nx, nz)
                x = (dx*nz-dz*nx)/h-u
                y = dy*h-(dx*nx+dz*nz)*ny/h-v
                z = dx*nx+dy*ny+dz*nz + (1.-self.rig.mount_gain)*row[18]-w
                pitch = c+self.rig.pitch_gain*row[18]/.19
                scale = hypot(length, pitch)
                return _sphere(tx*x+ty*y, ((a*x+b*y)*pitch/length-z*length)/scale,
                               (a*x+b*y+pitch*z)/scale, focal)
            circles = [wrist(row) for row in rows]
            width, height = 480, 640
        else:
            points = (rows[:, 12:15]-self.table.eye) @ self.table.axes.T
            circles = [_sphere(x, y, z, self.table.focal) for x, y, z in points]
            width, height = 640, 480
        if any(item is None for item in circles):
            return
        x, y, r = np.mean(circles, axis=0)
        x += (width-1)/2
        y += (height-1)/2
        if _visible(x, y, r, width, height):
            return float(x), float(y), float(r)

    def _proxy(self, t, rows):
        cfg = self.cfg
        face = None if self.wrist else _face(self.table, rows[:, 6:9], rows[:, 9:12])
        ball = self._circle(rows)
        # Projection alone cannot model the R8 color detector at low illumination.
        if cfg.gain < .35:
            face = ball = None
        noise = self.noise.normal(0., cfg.noise_px, 4)
        if face is not None:
            x, y, r = face
            face = (float(x+noise[0]), float(y+noise[1]), r)
        if ball is not None:
            x, y, r = ball
            x, y = float(x+noise[2]), float(y+noise[3])
            if self.wrist and not (0 <= x < 480 and 0 <= y < 640):
                ball = None
            else:
                ball = (x, y, r)
        if ball is not None and face is not None:
            gap = face[1]-ball[1]
            if self.last_gap is not None:
                stamp, prev = self.last_gap
                if t-stamp <= .085:
                    r += cfg.closing*max(0., prev-gap)*cfg.shutter_s/(t-stamp)
                    ball = (x, y, float(r))
            self.last_gap = t, gap
        else:
            self.last_gap = None
        return face, ball

    def read_until(self, now, history, origin):
        c = self.cfg
        def lookup(times):
            ix = history[:, 0].searchsorted(times, side="right")-1
            if np.any((ix < 0) & (times >= origin)) or np.any(times > now):
                raise ValueError("Insufficient exposure history")
            return history[np.maximum(0, ix)]
        while self.next+c.process_s <= now:
            t = self.next
            self.next += c.period_s*(1.+.5*(self.rng.random() < c.skip_probability))
            self.next += self.rng.uniform(-c.jitter_s, c.jitter_s)
            if self.rng.random() < c.drop_probability:
                self.last_gap = None
                continue
            if self.full is None:
                face, ball = self._proxy(t, lookup(t+self.offsets))
            else:
                view = self.full.read(t, lambda at: geometry(lookup(at)))
                face, ball = (None if view[k] is None else tuple(map(float, view[k]))
                              for k in ("face", "ball"))
            yield t, t+c.process_s, face, ball


class Cameras:
    """Separate host clocks with a measured held blade and exposure-complete frames.

    Time follows the court. Before the initial row, hold its geometry and ball
    still. A warmup batch can contain multiple frames. Registration can fail.
    """
    def __init__(self, seed=0, *, mode="proxy", rig=optics.Rig(),
                 side=SIDE, wrist=WRIST, warmup_s=.4):
        if mode not in ("proxy", "mjpg") or not isfinite(warmup_s) or warmup_s < 0:
            raise ValueError("Expected proxy or mjpg and finite nonnegative warmup")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Expected nonnegative camera seed")
        if hypot(*rig.wrist_aim[:2]) < 1.e-8:
            raise ValueError("Degenerate wrist lens")
        # Court supplies the full blade displacement along its normal.
        rig = replace(rig, blade_gain=1.)
        self._streams = [_Stream(c, k == 1, rig, mode, 6*int(seed)+3*k)
                         for k, c in enumerate((side, wrist))]
        self._warmup = warmup_s
        self._history = None
        self._wrist = []
        self._used = set()
        self._support = max(c.age_s+c.shutter_s/2+c.process_s for c in (side, wrist)) + .04
        self.blade = None

    def step(self, samples):
        """Ingest this lane's start row or one whole native dense interval."""
        block = np.atleast_2d(np.asarray(samples, dtype=float))
        start = self._history is None
        if (block.shape != (1 if start else 22, 26)
                or not np.isfinite(block[:, [0, *range(6, 15), 18]]).all()
                or np.any(abs(np.sum(block[:, 9:12]**2, axis=1)-1) > 1.e-5)
                or np.any(abs(block[:, 10]) > .999)):
            raise ValueError("Expected one valid field court lane")
        now = float(block[-1, 0])
        if start:
            self._origin = now
            self._history = block.copy()
            for stream in self._streams:
                stream.next += now-self._warmup
        else:
            prior = self._history[-1, 0]
            if (block[0, 0] <= prior or np.any(np.diff(block[:, 0]) <= 0)
                    or abs(now-prior-1./30) > 1.e-8):
                raise ValueError("Out of sequence dense interval")
            self._history = np.concatenate((self._history, block))
        side, wrist = self._streams
        self._wrist.extend(wrist.read_until(now, self._history, self._origin))
        batch, blades = [], []
        for t, done, face, ball in side.read_until(now, self._history, self._origin):
            if face is not None:
                blades.append(face)
            valid = (x for x in self._wrist if t-x[0] < .065 and x[0] <= t+.050)
            pair = min(valid, key=lambda x: abs(x[0]-t), default=None)
            wt = wd = mark = None
            repeated = False
            if pair is not None and pair[3] is not None:
                wt, wd, _, mark = pair
                repeated = wt in self._used
                self._used.add(wt)
            batch.append(Frame(t, done, face[:2] if face else None, ball, mark, wt, wd, repeated, None))
        if start and len(blades) >= 3:
            self.blade = tuple(map(float, np.median(blades, axis=0)))
        self._wrist = [r for r in self._wrist if r[0] > now-side.cfg.process_s-.065]
        self._used.intersection_update(w[0] for w in self._wrist)
        cutoff = self._history[:, 0].searchsorted(now-self._support)
        if cutoff > 1:
            self._history = self._history[cutoff-1:].copy()
        return tuple(batch)
