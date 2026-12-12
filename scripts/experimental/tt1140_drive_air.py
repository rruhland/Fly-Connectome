"""Evaluator-only changes to servo goals and free flight on the TT1113 fixture.

Construct and replay inside the same TT1064 neck / TT1056 brace / TT1055
board contexts as TT1113. The caller supplies the table camera and learned
optics. Only TT1061 observations and public limits go to a player.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import cos, radians, sin, tau
from types import MappingProxyType
from unittest.mock import patch

import numpy as np

from . import tt1110_common_body as J
from .tt4_arena import BALL_MASS, BALL_RADIUS
from .tt4_transfer_trial import _read
from .tt29_rally_physics import DRAG, LIFT

W, V, B = J.W, J.V, J.B
COUNT = tau / 4096


@dataclass(frozen=True, kw_only=True)
class Dynamics(W.Physics):
    """All native multipliers remain one. Additional settings are synthetic."""
    poll_steps: int
    tau_ms: float
    half_play_counts: float
    bearing_deg: float
    mean_mps: float
    gust_mps: float
    gust_hz: float

    def wind(self, t):
        angle = radians(self.bearing_deg)
        speed = self.mean_mps + self.gust_mps * sin(tau * self.gust_hz * t)
        return np.array((speed * cos(angle), speed * sin(angle), 0.))


PROFILES = MappingProxyType({
    'geared': Dynamics(poll_steps=4, tau_ms=12., half_play_counts=2.,
                       bearing_deg=25., mean_mps=.12, gust_mps=.06, gust_hz=.65),
    'draft': Dynamics(poll_steps=2, tau_ms=5., half_play_counts=.75,
                      bearing_deg=155., mean_mps=.72, gust_mps=.32, gust_hz=.42),
})
SEEDS = MappingProxyType({
    'geared': tuple(range(1140100000, 1140100024)),
    'draft': tuple(range(1140200000, 1140200024)),
})


class Drive:
    """Sampled reference with a rate-independent play operator and one pole."""

    def __init__(self, p, dt, initial, low, high):
        self.period = p.poll_steps
        self.low, self.high = low, high
        self.play = COUNT * p.half_play_counts * np.array([1., 1.25, 1., 1.5, .75])
        self.alpha = -np.expm1(-1000 * dt / (p.tau_ms * np.array([1., 1.2, 1.1, .9, .8])))
        self.transmitted = initial.copy()
        self.goal = initial.copy()
        self.steps = 0

    def advance(self, request):
        self.steps += 1
        if self.steps % self.period == 0:
            packet = np.clip(COUNT * np.rint(request / COUNT), self.low, self.high)
            # Keep the last tooth engaged until motion consumes the clearance.
            self.transmitted = np.clip(self.transmitted, packet - self.play, packet + self.play)
        self.goal += self.alpha * (self.transmitted - self.goal)
        return self.goal


def air_force(relative, spin):
    """Quadratic drag and saturating Magnus lift in the moving air frame."""
    speed = np.linalg.norm(relative)
    if speed == 0.:
        return np.zeros(3)
    # At low spin recover the measured TT29 slope. At high spin the lift
    # magnitude is at most m LIFT |relative|² / radius, including at the apex.
    slope = LIFT * speed / np.hypot(speed, BALL_RADIUS * np.linalg.norm(spin))
    return BALL_MASS * (-DRAG * speed * relative + slope * np.cross(spin, relative))


class _Court(W._Court):
    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self.axes = axes = self._arm_ids[1][2][:5]
        self.drive = Drive(self.physics, self.model.opt.timestep, self.data.ctrl[axes],
                           self._joint_low[axes], self._joint_high[axes])
        self._peak_lag = np.zeros(5)
        self._trace = sha256()
        return out

    def _aerodynamics(self):
        # Retain native grasp checks, spin decay, motor audit and torque bounds.
        super()._aerodynamics()
        force = air_force(self.velocity - self.physics.wind(self.data.time), self.spin)
        self.data.xfrc_applied[self._ball_body, :3] = force
        self._request = self.data.ctrl[self.axes]
        goal = self.drive.advance(self._request)
        self.data.ctrl[self.axes] = goal
        np.maximum(self._peak_lag, abs(self._request - goal), out=self._peak_lag)
        self._trace.update(goal.tobytes())
        self._trace.update(force.tobytes())

    def _contacts(self, incoming):
        # Restore the public reference before the next integration or read.
        self.data.ctrl[self.axes] = self._request
        super()._contacts(incoming)

    def motor_audit(self):
        return dict(super().motor_audit(), steps=self.drive.steps,
                    max_reference_error_rad=self._peak_lag.tolist(),
                    goals_and_force_sha256=self._trace.hexdigest())


class _World(V.WristWorld):
    def __init__(self, profile, view):
        if view not in ('hybrid', 'wrist'):
            raise ValueError('Expected hybrid or wrist')
        self.view = view
        W.BounceWorld.__init__(self, physics=PROFILES[profile], court_cls=_Court)
        try:
            self.arena.width, self.arena.height = V.WIDTH, V.HEIGHT
            rig, hardware = B.hardware(self.arena)
            expected = _read(J.H.pilot.ROOT/'summary.json')['hardware']
            for key in ('aperture', 'board_axes', 'module_g', 'lens_fovy'):
                assert hardware[key] == expected[key]
            # TT1064's witness used a 1.40× loaded paddle. Verify geometry,
            # mass-normalized inertia and attachment with the native mass.
            actual = J.G.dimensions(self)
            loaded = _read(J.G.ROOT/'summary.json')['changed']
            for key in ('mass', 'inertia'):
                np.testing.assert_allclose(np.array(actual.pop(key)) * J.P.PROFILES['loaded'].paddle_mass,
                                           loaded.pop(key), atol=1e-14, rtol=0.)
            assert actual == loaded
            self._wrist = rig.wrist
            self._lenses = {'left': rig.fixed['left']} if view == 'hybrid' else {}
        except Exception:
            self.close()
            raise


def make_world(profile, *, view='hybrid'):
    """Use inside the common assembly contexts. Apply table optics separately."""
    return _World(profile, view)


def check_drop(tape, guard):
    """Fresh command reissue, independent flights and CAD, without rendering."""
    matches = [k for k, v in PROFILES.items() if asdict(v) == tape['physics']]
    if len(matches) != 1:
        raise ValueError('Unknown drive and air assignment')
    w = make_world(matches[0], view=tape['view'])
    try:
        w.reset(tape['seed'])
        assert not any(row['inside'] for row in J.audit.drops.shell_vertices(guard, w.arena))
        audit = J.contact.Simultaneous(w.arena, guard)
        audit.geometry()
        with patch.object(w.arena, '_contacts', audit.watch):
            for i, u in enumerate(tape['actions']):
                if w.step(u):
                    assert i == len(tape['actions']) - 1
        out = w.record()
        assert out.keys() == tape.keys()
        assert all(out[k] == tape[k] for k in out.keys() - {'rgb_sha256', 'observed'})
        result = audit.check(tape)
        assert result['blade_gripper_m'] > 0.
        assert result['samples'] == out['motor']['steps'] + 1
        return dict(samples=result['samples'], minimum_m=result['nearest'][2],
                    gap=result['blade_gripper_m'], verified=result['verified'],
                    trace=out['motor']['goals_and_force_sha256'],
                    simultaneous=result.get('simultaneous'))
    finally:
        w.close()
