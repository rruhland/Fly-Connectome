"""CL2098. Offline synthetic feeds, independent of actors, recorded launches and outcomes."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import expm1

import numpy as np

VERSION = "CL2098-geometry-v1"
FIELDS = tuple(f"{prefix}_{axis}" for prefix in ("pos", "vel", "w_vel") for axis in "xyz")
WINDOWS = ("strict", "expanded", "shell")
# TT301's open intervals, including the original floating-point endpoints.
LO = (-.54, -2.0349999999999997, .09699999999999999, -2.04, 2.375, -.74)
HI = (.54, -.41500000000000004, .7330000000000001, 2.04, 6.875, 3.34)
EXT = tuple(.05*(b-a) for a,b in zip(LO, HI))
EDGE_LO = tuple(a-d for a,d in zip(LO, EXT))
EDGE_HI = tuple(b+d for b,d in zip(HI, EXT))


def digest(value):
    """Same canonical JSON encoding as TT19."""
    raw = json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return sha256(raw.encode()).hexdigest()


def fingerprint(shot):
    return digest({key: shot[key] for key in FIELDS})


def integer(x, low, high):
    if type(x) is not int or not low <= x < high:
        raise ValueError(f"Expected integer in [{low},{high})")
    return x


def proposal(rng):
    """One joint draw. Goal coordinates are uncertain aims, never landing tests."""
    a,b,c,d,e,f,g,h = map(float, rng.standard_normal(8))
    x, y, z = .06+.275*a, -1.18+.31*b, .43+.122*c
    vy = 5.08+.92*d-.8*(y+1.16)
    wx, wy, wz = -38.7+34*e, -1.95+17*f, -.74+25*g
    target_x, target_y = rng.uniform([-.60, .36], [.62, 1.35])
    # Well-defined even on proposals beyond the widest six-dimensional box.
    # The guards below affect only already-inadmissible y or vy.
    span = float(target_y)-min(y, -.30)
    rate = .13292255284918064*max(2., vy)
    t = expm1(.13292255284918064*span)/rate
    vx = (float(target_x)-x)*vy/span
    gravity = 9.81-.0014302478314609916*(wx*vy-wy*vx)
    vz = ((.02-z)*rate+gravity*t)/-expm1(-rate*t)-gravity/rate+.19*h
    return x,y,z,vx,vy,vz,wx,wy,wz


def inside(q, low=LO, high=HI):
    return all(a < v < b for a,v,b in zip(low, q[:6], high, strict=True))


def eligible(q, window):
    if window == "strict":
        return inside(q)
    if window not in WINDOWS:
        raise ValueError(window)
    return inside(q, EDGE_LO, EDGE_HI) and (window == "expanded" or not inside(q))


@dataclass(frozen=True)
class Source:
    """A study owns an entire stream namespace, including every replacement."""
    study: int
    starts: int
    window: str = "strict"

    def __post_init__(self):
        integer(self.study, 2098, 1 << 14)
        integer(self.starts, 1, (1 << 16)+1)
        if self.window not in WINDOWS:
            raise ValueError(self.window)

    def address(self, i, point):
        # 14 + 2 + 16 + 16 + 2 fixed-width bits beneath a positive high bit.
        # All values are below 2**53 and outside the historical seed domain.
        integer(i, 0, self.starts)
        integer(point, 0, 1 << 16)
        return ((1 << 51) | (self.study << 36) | (WINDOWS.index(self.window) << 34)
                | (i << 18) | (point << 2))

    def draw(self, i, point=0):
        k = self.address(i, point)
        rng = np.random.Generator(np.random.PCG64(k+3))
        for attempt in range(1, 4097):
            q = proposal(rng)
            if eligible(q, self.window):
                seed = k+1
                card = dict(id=k, mode="full", index=i if point == 0 else point, seed=seed,
                            key=f"full-{i if point == 0 else point}-{seed}",
                            opening="random", profile="reach", reply_seed=k+2,
                            exposure=("compact", "lateral")[i % 2])
                return card, dict(id=k, **dict(zip(FIELDS, q, strict=True))), attempt
        raise RuntimeError("No proposal within envelope, stream incomplete")

    def serve(self, i, point):
        return self.draw(i, point)[:2]

    def recipe(self):
        return dict(source=VERSION, **asdict(self))


def source(recipe):
    if recipe.get("source") != VERSION or set(recipe) != {"source","study","starts","window"}:
        raise ValueError("Expected a CL2098 stream declaration")
    return Source(recipe["study"], recipe["starts"], recipe["window"])


def serve(recipe, i, point):
    return source(recipe).serve(i, point)
