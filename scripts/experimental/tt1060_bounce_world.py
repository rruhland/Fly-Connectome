"""Single-ball SO-101 practice. Call observe, then issue one joint command.

Only the results of observe and the public score belong at the player interface.
The world, event log and command tape are for the evaluator.
"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np

from .tt4_arena import SOLVER_SUBSTEPS, TABLE_HEIGHT, mujoco
from .tt19_view_trial import CAMERAS
from .tt24_bounce import (_HOME, _camera_axes, MIN_RISE, MIN_AIRBORNE,
                          MIN_IMPACT_SPEED, MIN_LAUNCH_SPEED, MAX_CONTACT_TIME)
from .tt29_fast_camera import StereoRenderer, native_ball_pixels
from .tt29_rally_physics import DRAG, RallyArena
from .tt29_vision import Rig

# Public setup, world coordinates in metres. RISE is an optional aim, never a cap.
READY = tuple(_HOME.tolist())
CENTER = np.array([0., -.994, 1.1044])
RISE = .12
DT = 1 / 60
MAX_COMMAND = .8
WIDTH, HEIGHT = 192, 144
MIN_GAP = .01


@dataclass(frozen=True)
class Physics:
    """Evaluator-only multipliers. Delay counts 480 Hz solver steps."""

    mass: float = 1.         # ball
    paddle_mass: float = 1.  # blade and handle together
    gravity: float = 1.
    drag: float = 1.         # force at fixed velocity
    damping: float = 1.      # paddle normal contact
    stiffness: float = 1.
    friction: float = 1.     # paddle sliding friction
    gain: float = 1.         # servo kp and kv together
    strength: float = 1.     # fraction of torque available
    armature: float = 1.
    delay_steps: int = 0

    def __post_init__(self):
        if type(self.delay_steps) is not int or self.delay_steps < 0:
            raise ValueError('Expected nonnegative integer delay_steps')
        for k, v in asdict(self).items():
            if k != 'delay_steps' and (not np.isfinite(v) or v <= 0):
                raise ValueError(f'Expected positive finite {k}')
        if self.strength > 1:
            raise ValueError('May only reduce the native torque limits')

    def install(self, a):
        m = a.model
        for name, scale in [('ball', self.mass), ('learner_paddle', self.paddle_mass)]:
            m.body(name).mass[:] *= scale
            m.body(name).inertia[:] *= scale
        m.opt.gravity[:] *= self.gravity
        a.delta_drag += DRAG * (self.drag - 1)
        blade = m.geom('learner_racket')
        blade.solref[:] *= (self.stiffness, self.damping)
        blade.friction[0] *= self.friction
        axes = a._arm_ids[1][2]
        m.actuator_gainprm[axes, 0] *= self.gain
        m.actuator_biasprm[axes, 1:3] *= self.gain
        m.actuator_forcerange[axes] *= self.strength
        m.dof_armature[a._near_dofs] *= self.armature
        mujoco.mj_setConst(m, a.data)


class _Court(RallyArena):
    """Same position servos, motor envelope, aerodynamic forces and ball contacts."""

    def _model_document(self):
        doc = super()._model_document()
        # Keep TT4's actuator indexing intact. No far-arm commands or collisions.
        for geom in doc.find(".//body[@name='rival_base']").iter('geom'):
            geom.attrib.update(contype='0', conaffinity='0', rgba='0 0 0 0')
        # As in TT24, touching a link or the handle must also cost the ball.
        for geom in doc.find(".//body[@name='learner_base']").iter('geom'):
            geom.set('conaffinity', str(int(geom.get('conaffinity', '0')) | 1))
        doc.find(".//geom[@name='learner_handle']").set('conaffinity', '1')
        return doc

    def __init__(self, physics):
        self.physics = physics
        super().__init__(width=WIDTH, height=HEIGHT, frameskip=4, max_steps=2**31-1,
                         rate_scale=MAX_COMMAND, motor_envelope=True, velocity_guard=True)
        if physics != Physics():
            physics.install(self)
        # Each fixed lens sees the air above the blade from a different side.
        for name, side in [('left', -1), ('right', 1)]:
            camera = self.model.camera(CAMERAS[name][0])
            camera.pos[:] = (side * .55, -1.45, 1.62)
            camera.fovy[0] = 39.
            axes = _camera_axes(camera.pos, CENTER + (0., 0., .125))
            mujoco.mju_mat2Quat(camera.quat, np.ascontiguousarray(axes).ravel())
        self._color_roles()
        self.model.geom('rival_racket').rgba[3] = 0

    def _arm_home(self, side):
        return (READY, ()) if side == 1 else super()._arm_home(side)

    def _opening(self):
        rng = self._rng
        self.ball[:] = CENTER + rng.uniform((-.012, -.012, .20), (.012, .012, .28))
        self.velocity[:] = rng.uniform((-.025, -.025, -.15), (.025, .025, -.02))

    def reset(self, *, seed=None, render=False, server=-1):
        super().reset(seed=seed, render=False, server=server)
        self._pipeline = deque(self.data.ctrl.copy() for _ in range(self.physics.delay_steps))
        self._serving = self._touching = False
        self._flight = None
        self._color_roles()
        self._event('release')
        self.events[-1]['step'] = 0
        return self.render_cameras() if render else None

    def _aerodynamics(self):
        super()._aerodynamics()
        # Integrate commands at the same rate in every environment. Only the
        # target reaching the physical motor is delayed. Never delay sensors.
        if self._pipeline:
            self._pipeline.append(self.data.ctrl.copy())
            self.data.ctrl[:] = self._pipeline.popleft()

    def _contacts(self, incoming):
        # RallyArena applies velocity-dependent torque bounds for one substep.
        self.model.actuator_forcerange[self._arm_ids[1][2]] = self._motor_limits
        self._motor_limits = None
        if self._pipeline:
            self.data.ctrl[:] = self._pipeline[-1]
        ball, blade = self._geom_ids['ball'], self._racket_ids[1]
        face = None
        for contact in self.data.contact:
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            if ball not in (a, b):
                self._end(0, 'arm_collision')
                return
            other = b if a == ball else a
            if other != blade:
                self._end(0, 'drop')
                self.events[-1]['collider'] = self._collider_names[other]
                return
            face = contact.frame[:3] * (-1 if a == ball else 1)
        if not self.grasped:
            self._end(0, 'lost_grip')
            return
        if self.ball[2] < TABLE_HEIGHT:
            self._end(0, 'drop')
            return
        t = self.data.time
        if face is not None:
            # Contacts and geom poses refer to the beginning of this solver step.
            if not self._touching:
                self.contacts += 1
                normal = self.data.geom_xmat[blade].reshape(3, 3)[:, 2]
                alignment = abs(float(face @ normal))
                self._event('contact', index=self.contacts, incoming=incoming,
                            normal=face.tolist(), alignment=alignment,
                            center=self.paddle.tolist(), impact=self.data.geom_xpos[ball].tolist())
                self._flight = None
                self._touching = True
                self._start = t
                if face[2] <= .55 or alignment <= .95:
                    self._end(0, 'rim_or_underside')
                elif incoming[2] < -MIN_IMPACT_SPEED:
                    self._flight = dict(index=self.contacts,
                                        impact_z=float(self.data.geom_xpos[ball, 2]))
            elif t - self._start > MAX_CONTACT_TIME:
                self._end(0, 'resting')
            return
        flight = self._flight
        if self._touching:
            self._touching = False
            if flight is None or incoming[2] <= MIN_LAUNCH_SPEED or t - self._start > MAX_CONTACT_TIME:
                self._flight = None
                return
            flight.update(launch_time=t, launch_vz=incoming[2], gap=0.,
                          apex_z=float(self.data.geom_xpos[ball, 2]))
        if flight is None:
            return
        # A new impact cancels any unqualified flight. A qualified flight pays
        # exactly once, at the apex, after sustained physical separation.
        gap = mujoco.mj_geomDistance(self.model, self.data, ball, blade, 5., None)
        flight['gap'] = max(flight['gap'], gap)
        flight['apex_z'] = max(flight['apex_z'], float(self.ball[2]))
        if self.velocity[2] <= 0:
            self._flight = None
            rise = flight['apex_z'] - flight['impact_z']
            air = t - flight['launch_time']
            if rise >= MIN_RISE and air >= MIN_AIRBORNE and flight['gap'] >= MIN_GAP:
                self.legal_returns += 1
                self._event('bounce', score=self.legal_returns, rise=rise, airborne=air, **flight)


def triangulate(frames, lenses):
    """Two orange RGB components and the surveyed lens transforms only."""
    rays = []
    eyes = []
    for name in ('left', 'right'):
        sight = native_ball_pixels(frames[name])
        if sight is None or sight.clipped or sight.area < 12:
            return None
        rays.append(lenses[name].ray(sight.center))
        eyes.append(lenses[name].eye)
    rays = np.array(rays)
    ranges = np.linalg.lstsq(np.stack([rays[0], -rays[1]], axis=1), eyes[1] - eyes[0],
                             rcond=None)[0]
    points = eyes + ranges[:, None] * rays
    if min(ranges) <= 0 or np.linalg.norm(points[0] - points[1]) > .008:
        return None
    return points.mean(axis=0)


class BounceWorld:
    """Evaluator. A reset starts one continuous drop. No time or score cap."""

    def __init__(self, *, physics=None, court_cls=_Court):
        if not isinstance(physics, Physics):
            physics = Physics(**({} if physics is None else physics))
        self.arena = a = court_cls(physics)
        self._lenses = Rig.from_arena(a).fixed
        self._renderer = None
        self._axes = a._arm_ids[1][2]
        stride = a._joint_increments[self._axes] * a.frameskip * SOLVER_SUBSTEPS
        self.limits = stride, a._joint_low[self._axes], a._joint_high[self._axes]
        self.reset(0)

    def reset(self, seed):
        self.arena.reset(seed=int(seed))
        self._actions = []
        self._last = self._x = None
        self._seen = -1
        self._images = sha256()
        self._observations = []

    @property
    def ticks(self):
        return self.arena.steps

    @property
    def score(self):
        return self.arena.legal_returns

    @property
    def reason(self):
        return self.arena.reason

    def rgb(self):
        if self._renderer is None:
            self._renderer = StereoRenderer(self.arena)
        return self._renderer.capture()

    def _position(self, frames, q):
        return triangulate(frames, self._lenses)

    def observe(self):
        """Return current stereo position and backward velocity, q, and servo target.

        Optical output is None until two adjacent image pairs yield detections.
        Repeated observation at a single control instant is idempotent.
        """
        if self._seen != self.ticks:
            frames = self.rgb()
            for frame in frames.values():
                self._images.update(frame.tobytes())
            pos = self._position(frames, self.arena.joints)
            self._x = None
            if pos is not None and self._last is not None and self._seen == self.ticks - 1:
                self._x = np.r_[pos, (pos - self._last) / DT]
            self._seen = self.ticks
            self._last = pos
            self._observations.append(self.ticks)
        return (None if self._x is None else self._x.copy(),
                self.arena.joints, self.arena.data.ctrl[self._axes].copy())

    def step(self, u):
        """Apply one direct six-axis command with the gripper held, return done."""
        u = np.asarray(u, dtype=float)
        if (u.shape != (6,) or not np.isfinite(u).all() or
                np.max(abs(u)) > MAX_COMMAND or u[5] != 0.):
            raise ValueError('Expected six finite rates in [-.8, .8] and zero gripper')
        _, _, done, cap, _ = self.arena.step(u, render=False)
        self._actions.append(u.tolist())
        return done or cap

    def record(self):
        """JSON evidence for full drops or explicitly censored prefixes."""
        a = self.arena
        return dict(seed=a.seed, physics=asdict(a.physics),
                    ticks=self.ticks, score=self.score, reason=self.reason,
                    actions=deepcopy(self._actions), events=json.loads(json.dumps(a.events)),
                    observed=self._observations.copy(), rgb_sha256=self._images.hexdigest(),
                    motor=a.motor_audit(), time=a.data.time)

    def reissue(self, tape, *, verify_rgb=True):
        """Replay commands through fresh dynamics. Verify complete evaluator evidence."""
        if tape['physics'] != asdict(self.arena.physics):
            raise ValueError('Different physics configuration')
        self.reset(tape['seed'])
        seen = set(tape['observed']) if verify_rgb else set()
        for i, u in enumerate(tape['actions']):
            if i in seen:
                self.observe()
            self.step(u)
        if self.ticks in seen:
            self.observe()
        result = self.record()
        skip = set() if verify_rgb else {'observed', 'rgb_sha256'}
        if any(result[k] != tape[k] for k in result.keys() - skip):
            raise ValueError('Command reissue diverged')
        return result

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.arena.close()
