"""Learn displacement after an isolated native position write. All units raw ticks."""
from dataclasses import dataclass
from math import copysign, exp, isfinite, sqrt

import numpy as np

AXES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
DEG = 360 / 4095


@dataclass(frozen=True)
class Write:
    joint: str
    start: float
    target: float
    speed: float
    acceleration: float
    cap: float

    def __post_init__(self):
        if (self.joint not in AXES or
                not all(map(isfinite, (self.start, self.target, self.speed, self.acceleration, self.cap))) or
                min(self.speed, self.acceleration, self.cap) <= 0):
            raise ValueError("Expected a measured start and positive native profile settings")

    @property
    def delta(self):
        return self.target - self.start

    def profile(self, elapsed, delay, gain=100., scale=1., offset=0., limit=float("inf")):
        if not isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid elapsed time")
        distance = abs(self.delta)
        if not distance:
            return 0.
        t = max(elapsed - delay, 0.)
        a = self.acceleration * gain
        v = min(self.speed * scale, sqrt(distance * a), limit)
        rise = v / a
        fall = max(rise, distance / v)
        if t < rise:
            x = .5 * a * t * t
        elif t < fall:
            x = v * (t - .5 * rise)
        else:
            x = distance - .5 * a * max(rise + fall - t, 0.) ** 2
        return copysign(1., self.delta) * (x + offset * (1 - exp(-t / .1)))

    def features(self, elapsed):
        # A shared family of delays plus local deviations by joint, sign and cap.
        profiles = np.array([self.profile(elapsed, delay) for delay in (0., .04, .08, .12, .16)])
        local = profiles[[0, 2, 4]]
        axis = np.eye(len(AXES))[AXES.index(self.joint)]
        sign = copysign(1., self.delta)
        factors = np.r_[axis, sign * axis, 200 / self.cap, 200 / self.cap * axis]
        return np.r_[profiles, np.outer(factors, local).ravel()] / 50.


@dataclass(frozen=True)
class Retarget(Write):
    """Recent measured motion and earlier target, expressed in the same raw units."""
    velocity: float
    previous: float

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.velocity) or not isfinite(self.previous):
            raise ValueError("Invalid action history")

    def features(self, elapsed):
        base = super().features(elapsed)
        braking = abs(self.velocity) / (100 * self.acceleration)
        dt = min(elapsed, braking)
        momentum = self.velocity * elapsed
        coast = self.velocity * dt - copysign(50 * self.acceleration * dt**2, self.velocity)
        gap = self.previous - self.start
        history = np.array([momentum, coast, np.clip(gap, -40, 40), np.tanh(gap/8)*10,
                            np.sign(gap)*min(abs(gap), elapsed*self.speed)])
        opposing = self.delta * gap < 0
        return np.r_[base, history / 50., opposing * history / 50.]

    def isolated(self):
        return Write(self.joint, self.start, self.target, self.speed, self.acceleration, self.cap)


class Response:
    """Ridge regression on measured changes relative to a nominal profile."""
    def __init__(self):
        self.gram = self.rhs = None
        self.n = 0

    def predict(self, write, elapsed):
        nominal = write.profile(elapsed, .08)
        if self.n == 0:
            return nominal
        return nominal + float(write.features(elapsed) @ np.linalg.solve(self.gram, self.rhs))

    def learn(self, write, elapsed, motion):
        x = write.features(elapsed)
        if not isfinite(motion):
            raise ValueError("Missing encoder displacement")
        if self.n == 0:
            self.gram = .1 * np.eye(len(x))
            self.rhs = np.zeros(len(x))
        self.gram += np.outer(x, x)
        self.rhs += x * (motion - write.profile(elapsed, .08))
        self.n += 1
