"""Independent checks on TT1075 mechanics. No player or scored releases."""

from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import tt1060_bounce_world as world
from . import tt1075_held_physics as held
from .tt4_arena import BALL_MASS, BALL_RADIUS, GRAVITY, mujoco
from .tt4_transfer_trial import _hash, _write
from .tt19_so101 import BLADE, PADDLE_BODY, RATES
from .tt29_rally_physics import DRAG

ROOT = Path('artifacts/tt1075_held_physics')
# The default constructor seed, disjoint from both planned rosters.
BENCH_SEED = 0
PULSE = np.array([.32, -.11, .09, .08, -.16, 0.])


def check_compiled(w, spec):
    """Catch wrong geom priority, unbalanced PD gains or stale mass constants."""
    a = w.arena
    m = a.model
    axes = a._arm_ids[1][2]
    blade = m.geom(BLADE)
    eq = np.testing.assert_allclose
    eq([a.control_dt, m.opt.timestep], [1/60, 1/480])
    eq(w.limits[0], np.array(RATES) / 60)
    eq(a.joints, world.READY)
    eq(m.opt.gravity, [0., 0., -GRAVITY * spec.gravity])
    eq(m.dof_armature[a._near_dofs], .028 * spec.armature)
    eq(m.actuator_forcerange[axes, 1], 3.35 * spec.strength)
    eq(m.actuator_forcerange[axes, 0], -3.35 * spec.strength)
    eq(m.actuator_gainprm[axes, 0], 998.22 * spec.gain)
    eq(m.actuator_biasprm[axes, 1], -998.22 * spec.gain)
    eq(m.actuator_biasprm[axes, 2], -2.731 * spec.gain)
    eq(m.geom('ball').size[0], BALL_RADIUS)
    eq(blade.size[:2], [.076, .006])
    eq(blade.solref, [-100000 * spec.stiffness, -25 * spec.damping])
    eq(blade.friction[0], .54 * spec.friction)
    assert blade.priority[0] > m.geom('ball').priority[0]
    ball, paddle = m.body('ball'), m.body(PADDLE_BODY)
    eq(ball.mass, BALL_MASS * spec.mass)
    eq(ball.inertia, .4 * BALL_RADIUS**2 * ball.mass[0])
    eq(paddle.mass, .115 * spec.paddle_mass)
    for body in (ball, paddle):
        eq(body.invweight0[0], 1 / body.mass[0])
        assert np.all(body.inertia > 0) and 2 * body.inertia.max() < body.inertia.sum()


def impact_bench(source):
    """Copy compiled surface properties to an immobile disk in vacuum.

    Sample 32 phases of the 480 Hz integrator at 2 m/s normal incidence.
    The speed ratio is a numerical check on the materials, not a prediction
    for a moving, compliant paddle or oblique, spinning ball.
    """
    mass = source.body('ball').mass[0]
    blade = source.geom(BLADE)
    radius, half_thickness = blade.size[:2]
    m = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option gravity="0 0 0" timestep="{source.opt.timestep}" integrator="implicitfast" iterations="25"/>
          <worldbody>
            <geom name="disk" type="cylinder" size="{radius} {half_thickness}"/>
            <body><freejoint/><geom name="sphere" type="sphere" size="{BALL_RADIUS}" mass="{mass}"/></body>
          </worldbody>
        </mujoco>""")
    for dest, origin in ((m.geom('disk'), blade), (m.geom('sphere'), source.geom('ball'))):
        for field in ('solimp', 'solref', 'friction', 'priority', 'condim'):
            getattr(dest, field)[:] = getattr(origin, field)
    ratios = []
    depth = 0.
    for phase in (np.arange(32) + .5) / 32:
        d = mujoco.MjData(m)
        d.qpos[2] = half_thickness + BALL_RADIUS + phase * 2 * m.opt.timestep
        d.qvel[2] = -2.
        for _ in range(16):
            mujoco.mj_step(m, d)
            if d.ncon:
                depth = max(depth, -d.contact[0].dist)
        assert not d.ncon and 0 < d.qvel[2] < 2.
        ratios.append(d.qvel[2] / 2)
    assert 0 < depth < BALL_RADIUS
    return dict(min_ratio=min(ratios), mean_ratio=float(np.mean(ratios)),
                max_ratio=max(ratios), deepest_overlap_m=depth)


def pulse(w, spec):
    """Verify a three-tick pulse before contact and integrate free fall separately."""
    w.reset(BENCH_SEED)
    a = w.arena
    check_compiled(w, spec)
    pos, v = a.ball.copy(), a.velocity.copy()
    release = np.r_[pos, v, a.joints, a.paddle].tolist()
    dt = a.model.opt.timestep
    drag = DRAG * spec.drag / spec.mass
    path = []
    for _ in range(3):
        for _ in range(8):
            v += dt * (a.model.opt.gravity - drag * np.linalg.norm(v) * v)
            pos += dt * v
        done = w.step(PULSE)
        assert not done and a.contacts == 0
        np.testing.assert_allclose(a.ball, pos, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(a.velocity, v, atol=1.e-12, rtol=0)
        path.append((a.joints - world.READY).tolist())
    np.testing.assert_allclose(a.data.time, .05)
    assert not a.data.warning.number.any()
    return dict(release=release, pulse_delta_rad=path, free_fall_m=release[2] - pos[2],
                effective_drag_per_m=drag, delay_ms=1000 * dt * spec.delay_steps)


def audit():
    checks = {}
    for name, spec in held.PROFILES.items():
        with closing(held.make_world(name)) as w:
            result = pulse(w, spec)
            assert result == pulse(w, spec)
            if name != 'native':
                assert result['release'] == checks['native']['release']
                assert result['pulse_delta_rad'] != checks['native']['pulse_delta_rad']
            checks[name] = dict(**result, profile=asdict(spec), fixed_disk=impact_bench(w.arena.model))
    return checks


def run():
    checks = audit()
    files = [Path(module.__file__) for module in (world, held)] + [Path(__file__)]
    ROOT.mkdir(exist_ok=True)
    _write(ROOT / 'bench.json', dict(
        pins={str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files},
        mujoco=mujoco.__version__, bench_seed=BENCH_SEED, command=PULSE.tolist(),
        screen=dict(profiles=held.SCREEN, seeds=held.SCREEN_SEEDS),
        confirmation=dict(profiles=held.COMPARISONS, seeds=held.CONFIRM_SEEDS),
        checks=checks))


if __name__ == '__main__':
    run()
