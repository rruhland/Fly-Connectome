import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.experimental.tt19_so101 import BLADE, GRIP_BODY
from scripts.experimental.tt244_fixed_stock_reach import StockReach, compress_path
from scripts.experimental.tt37_opponent import arena


@pytest.fixture(scope='module')
def stock():
    a = arena(width=64, height=48)
    try:
        yield a.model, StockReach(a.model)
    finally:
        a.close()


def test_relaxed_envelope_contains_rigid_blade_samples(stock):
    model, reach = stock
    rng = np.random.default_rng(244)
    d = mujoco.MjData(model)
    blade = model.geom(BLADE)
    grip = model.body(GRIP_BODY).id
    weld = model.eq_data[model.equality('tt19_grasp').id, 3:10]
    wr = Rotation.from_quat(np.roll(weld[3:], -1)).as_matrix()
    br = Rotation.from_quat(np.roll(blade.quat, -1)).as_matrix()
    qa = model.jnt_qposadr[reach.joints]
    bounds = np.asarray(reach.joint_ranges).T
    ball = model.geom('ball').size[0]
    samples = []
    for q in rng.uniform(*bounds, size=(1024, 5)):
        d.qpos[qa] = q
        mujoco.mj_kinematics(model, d)
        a = rng.uniform(0, 2 * np.pi)
        xy = min(1., 2 * rng.random()) * reach.radius * np.array([np.cos(a), np.sin(a)])
        surface = wr @ (blade.pos + br @ np.r_[xy, reach.thickness * rng.choice([-1, 1])]) + weld[:3]
        g = d.xmat[grip].reshape(3, 3)
        n = rng.normal(size=3)
        samples.append(d.xpos[grip] + g @ surface + n / np.linalg.norm(n) * ball)
    samples = np.asarray(samples)
    assert (reach.generous_gap(samples) < 0.).all()
    assert (reach.swept_gap(samples) < 0.).all()


def test_uses_flight_and_keeps_behind_endline(stock):
    _, reach = stock
    b = [0., .22, -.40, .78]
    # Interception depends on actual path, not whether bounce is short.
    stayed_short = [b, [.1, .22, -.48, .86], [.2, .22, -.50, .78]]
    behind = [b] + [[.01 * (i + 1), .55, y, 1.04] for i, y in enumerate(np.linspace(-.44, -1.55, 61))]
    assert compress_path(stayed_short, reach)['swept_min_gap_m'] > 0
    assert compress_path(behind, reach)['possible_beyond_endline']
    assert reach.swept_gap(np.array([[.7625, -1.305, 1.]]))[0] > .10
    assert .32 < reach.facts()['swept_max_receiver_half_xy_fraction'] < .36
