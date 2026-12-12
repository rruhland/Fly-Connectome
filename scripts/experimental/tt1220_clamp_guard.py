"""Opt-in far stroke check against the station's actual stationary table clamp."""
from contextlib import contextmanager
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt29_partner as plant

BODY = 'tt20_table_end_clamp'
PROFILE = 'tt1220-static-clamp-v1'


def copy_geom(body, source, **extra):
    """Keep dimensions, pose, filtering and contact law of a compiled primitive."""
    scalars = ('type', 'contype', 'conaffinity', 'condim', 'priority', 'margin', 'gap', 'solmix')
    vectors = ('pos', 'quat', 'size', 'friction', 'solref', 'solimp')
    body.add_geom(name=source.name, **{k:getattr(source, k)[0].item() for k in scalars},
                  **{k:getattr(source, k) for k in vectors}, **extra)


def stationary_model(arena):
    """Clone the isolated TT29 flight and include only the fixed clamp assembly."""
    flight = arena.partner.flight.model
    fixture = arena.model.body(BODY)
    if (fixture.weldid[0] != 0 or fixture.parentid[0] != 0 or np.any(fixture.pos)
            or not np.array_equal(fixture.quat, [1., 0., 0., 0.])):
        raise ValueError('Expected a table clamp fixed in world coordinates')
    spec = mujoco.MjSpec()
    spec.option.timestep = flight.opt.timestep
    spec.option.gravity[:] = flight.opt.gravity
    spec.option.iterations = flight.opt.iterations
    spec.option.integrator = flight.opt.integrator
    for i in range(flight.ngeom):
        g = flight.geom(i)
        if g.name != 'ball':
            copy_geom(spec.worldbody, g)
    ball = spec.worldbody.add_body()
    ball.add_freejoint()
    copy_geom(ball, flight.geom('ball'), mass=plant.BALL_MASS)
    names = set()
    for i in np.flatnonzero(arena.model.geom_bodyid == fixture.id):
        g = arena.model.geom(int(i))
        names.add(g.name)
        copy_geom(spec.worldbody, g)
    if 'tt29_clamp_top_plate' not in names:
        raise ValueError('Unrecognized clamp assembly')
    model = spec.compile()
    if (model.nq, model.nv, model.nbody) != (7, 6, 2):
        raise ValueError('Expected a single native free ball')
    return model, {model.geom(name).id for name in names}


def envelope(model, ids):
    """Maximum y and z at which the ball can contact this set of solids."""
    ball = model.geom('ball')
    limits = []
    for i in ids:
        g = model.geom(i)
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, g.quat)
        rot = rot.reshape(3, 3)
        center = g.pos + rot @ model.geom_aabb[i, :3]
        outer = center + abs(rot) @ model.geom_aabb[i, 3:]
        limits.append(outer + ball.size[0] + g.margin[0] + ball.margin[0])
    return np.max(limits, axis=0)[1:]


class Guard:
    def __init__(self, arena):
        self.partner = arena.partner
        self.model, self.fixed = stationary_model(arena)
        self.data = mujoco.MjData(self.model)
        self.front, self.top = envelope(self.model, self.fixed)
        self.dt = self.model.opt.timestep
        self.original = self.partner.flight._window
        self.candidates = self.checked = 0
        self.blocks = []

    def collision(self, position, velocity, spin, duration):
        """Simulate the clamped station only until the last relevant native knot."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:3], d.qvel[:3], d.qvel[3:] = position, velocity, spin
        mujoco.mj_forward(m, d)
        for _ in range(round(duration/self.dt)):
            plant._air(d.xfrc_applied[1], d.qvel[:3], plant._world_spin(d.qvel[3:], d.qpos[3:]))
            mujoco.mj_step(m, d)
            for contact in d.contact:
                if contact.efc_address < 0:
                    continue
                for i in contact.geom:
                    if i in self.fixed:
                        return dict(collider=m.geom(int(i)).name, time=float(d.time),
                                    location=contact.pos.tolist())
        return None

    def window(self, position, velocity, spin, side, bounced, horizon, *, min_y=None):
        path = self.original(position, velocity, spin, side, bounced, horizon, min_y=min_y)
        if min_y is None or not len(path):
            return path
        self.candidates += 1
        # TT29 stops as soon as outgoing vy ceases to be negative. Until its
        # first post-bounce knot, y is therefore bounded below by that knot.
        # Afterwards a contiguous sequence of knots above the inflated top
        # cannot touch the clamp in the native discrete collision checks.
        contiguous = np.all(np.diff(path[:, 0]) < self.dt*1.5)
        if contiguous and path[0, 2] > self.front and np.min(path[:, 3]) > self.top:
            return path
        self.checked += 1
        hit = self.collision(position, velocity, spin, path[-1, 0])
        if hit is None:
            return path
        # A prior physical opportunity remains usable. Never certify a
        # same-step or later patch through a terminal fixture collision.
        prefix = path[path[:, 0] < hit['time'] - self.dt/2]
        self.blocks.append(dict(hit, leg=len(self.partner.requests)-1, before=len(prefix),
                                original=len(path), velocity=velocity.tolist()))
        return prefix


@contextmanager
def enabled(arena):
    """Enter after TT1180 or TT1182 installs the partner, before launching."""
    guard = Guard(arena)
    with patch.object(arena.partner.flight, '_window', guard.window):
        yield guard
