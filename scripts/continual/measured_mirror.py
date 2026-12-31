"""CL1950. Offline SO-101 measured motion and a conditional desk flight.

Angles are relative to the first completed read. Interpolation requires the
following sample. Never use this replay as an available online observation.
No device, controller, command, continuation or action output.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np

HZ = 600
AXES = ("shoulder", "elbow", "wrist")
HERE = Path(__file__).parent


@dataclass(frozen=True)
class MeasuredMotion:
    """A single unbroken record. Use seconds and degrees, starting at zero."""

    time_s: np.ndarray
    pitch_deg: np.ndarray

    def __post_init__(self):
        t, q = (np.array(x, dtype=float, copy=True) for x in (self.time_s, self.pitch_deg))
        if (t.ndim != 1 or t.size < 2 or q.shape != (t.size, 3)
                or not np.isfinite(t).all() or not np.isfinite(q).all()
                or t[0] != 0 or np.any(q[0] != 0)):
            raise ValueError("Expected relative time and three pitch readings from zero")
        dt = np.diff(t)
        if np.any(dt <= 0) or np.any(dt > .055 + 1.e-12):
            raise ValueError("Nonmonotone or interrupted record")
        t.flags.writeable = q.flags.writeable = False
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "pitch_deg", q)

    def _segment(self, t, delay_s):
        t = np.asarray(t, dtype=float)
        if (not np.isfinite(t).all() or np.any(t < 0) or np.any(t > self.time_s[-1])
                or not np.isfinite(delay_s) or not 0 <= delay_s < np.diff(self.time_s).min()):
            raise ValueError("Outside measured support or invalid within-interval delay")
        j = np.searchsorted(self.time_s, t, side="left").clip(1, self.time_s.size-1)
        begin = self.time_s[j-1] + delay_s
        return j, t-begin, self.time_s[j]-begin

    def at(self, t, *, delay_s=0.):
        """Linearly interpolate from the adjacent readings, retaining both endpoints."""
        j, elapsed, duration = self._segment(t, delay_s)
        a = np.maximum(0., elapsed / duration)[..., None]
        return self.pitch_deg[j-1]*(1.-a) + self.pitch_deg[j]*a

    def velocity(self, t, *, delay_s=0.):
        """Segment rate in degrees/s. At a knot use the preceding interval except at 0."""
        j, elapsed, duration = self._segment(t, delay_s)
        rate = (self.pitch_deg[j] - self.pitch_deg[j-1]) / duration[..., None]
        return np.where((elapsed >= 0)[..., None], rate, 0.)


@lru_cache(maxsize=1)
def _body():
    # Same Ready and coefficient matrix as CL701 and CL1277, read without a JS runtime.
    text = (HERE / "action_identity.cjs").read_text()
    coef = np.array(json.loads(re.search(r"const coef=(\[.*?\]);", text, re.S)[1]))
    text = (HERE / "delayed_contacts.cjs").read_text()
    raw = re.search(r"const ready=encoder\(\[(.*?)\]\);", text)[1]
    tick = 2*np.pi/4096
    ready = tick*np.floor(np.fromstring(raw, sep=",") / tick + .5)
    return ready, coef.reshape(13, 2)


def kinematics(pitch_deg):
    """CL1461 forward kinematics. Return center from Ready (m) and surface normal."""
    from .cl1461_credit import pose

    q = np.asarray(pitch_deg, dtype=float)
    if q.ndim < 1 or q.shape[-1] != 3 or not np.isfinite(q).all() or q.size == 0:
        raise ValueError("Expected finite pitch readings")
    ready, coef = _body()
    angles = np.tile(ready, (q.size//3, 1))
    angles[:, 1:4] += np.deg2rad(q.reshape(-1, 3))
    out = np.array([pose(a, 0., coef) for a in angles])
    out[:, 0] -= pose(ready, 0., coef)[0]
    return out[:, 0].reshape(q.shape), out[:, 1].reshape(q.shape)


@dataclass(frozen=True)
class BladePath:
    """Read-only replay samples at 600 Hz, indexed from the first measured pose."""

    time_s: np.ndarray
    frames: tuple
    center_m: np.ndarray
    rig: object


def blade_path(motion: MeasuredMotion, *, tilt_deg=0., flex=False, delay_s=0.):
    """Construct the only arm samples consumed by the collision routine."""
    from . import desk_cameras as camera

    if not np.isfinite(tilt_deg):
        raise ValueError("Invalid blade tilt")
    rig = camera.Rig() if flex else camera.Rig(blade_gain=0.)
    mode = camera.Flex(*camera.oscillator())
    clock = np.arange(1 + int(motion.time_s[-1]*HZ)) / HZ
    if len(clock) < 2:
        raise ValueError("Insufficient duration for a flight step")
    p, n = kinematics(motion.at(clock, delay_s=delay_s))
    across = np.cross([0., 1., 0.], n)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    tilt = np.deg2rad(tilt_deg)
    n = np.cos(tilt)*n + np.sin(tilt)*np.cross(n, across)
    rot = np.stack((across, np.cross(n, across), n), axis=2)
    frames = []
    for i in range(len(clock)):
        bend = 0. if i == 0 else mode.advance(1/HZ, (p[i, 2]-p[i-1, 2])*HZ)
        frames.append(camera.Frame(None, p[i], rot[i], flex=bend))
    return BladePath(clock, tuple(frames), np.array([rig.face(f) for f in frames]), rig)


@dataclass(frozen=True)
class Flight:
    """A simulated path. No observation is imputed on or after an exit."""

    time_s: np.ndarray
    ball_m: np.ndarray
    hits: tuple
    end: str | None


def flight(blade: BladePath, position_m, velocity_m_s, *, elasticity=.54,
           spin_rad_s=None, friction=0.):
    """Advance the CL714 disk model, optionally with CL1293 tangential response."""
    from .flexible_desk import World

    p, v = (np.array(x, dtype=float, copy=True) for x in (position_m, velocity_m_s))
    if (p.shape != (3,) or v.shape != (3,) or not np.isfinite([p, v]).all()
            or not 0 < elasticity < 1):
        raise ValueError("Invalid incoming state")
    if (p-blade.center_m[0]) @ blade.frames[0].rotation[:, 2] <= .026:
        raise ValueError("Incoming state already at or below disk plane")
    # World.move reads only the rig, ball, velocity, elasticity, hits and end.
    # Replace all randomized initial conditions before the first native substep.
    if spin_rad_s is None:
        if friction != 0:
            raise ValueError("Specify launch spin, including a zero spin, to use friction")
        w = World(blade.rig, seed=0, kind="drop")
    else:
        spin = np.array(spin_rad_s, dtype=float, copy=True)
        if spin.shape != (3,) or not np.isfinite(spin).all() or not 0 <= friction <= 1:
            raise ValueError("Invalid rotation or friction")
        from .sliding_drop import Ball, FIRST
        w = Ball(blade.rig, seed=FIRST, kind="drop")
        w.spin, w.mu = spin, friction
    w.ball, w.velocity, w.elasticity = p, v, elasticity
    balls = np.empty_like(blade.center_m)
    balls[0] = p
    size = 1
    for j in range(1, len(blade.time_s)):
        w.move(1/HZ, True, blade.frames[j-1], blade.frames[j], float(blade.time_s[j]))
        if w.end is not None:
            break
        balls[j] = w.ball
        size += 1
    return Flight(blade.time_s[:size], balls[:size], tuple(w.hits), w.end)
