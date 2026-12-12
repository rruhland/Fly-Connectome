"""TT1075 checks use no player, assigned seeds or full drops."""

from contextlib import closing

import numpy as np
import pytest

pytest.importorskip('mujoco')

from scripts.experimental import tt1075_held_physics as held, tt1076_physics_audit as bench
from scripts.experimental.tt1060_bounce_world import _Court, READY, Physics


def test_disjoint_panels_and_fixed_conditions():
    assert set(held.SCREEN).isdisjoint(held.CONFIRM)
    assert held.COMPARISONS == ('native', *held.CONFIRM)
    assert set(held.SCREEN + held.CONFIRM) == set(held.PROFILES)
    seeds = held.SCREEN_SEEDS + held.CONFIRM_SEEDS
    assert bench.BENCH_SEED not in seeds
    assert len(set(seeds)) == len(seeds) == 72
    assert held.PROFILES['native'] == Physics()
    with pytest.raises(ValueError):
        held.make_world('unknown')
    with pytest.raises(ValueError):
        held.make_world('loaded', physics={})


def test_compiled_models_flight_and_passive_impact():
    checks = bench.audit()
    assert len({row['effective_drag_per_m'] for row in checks.values()}) == len(checks)
    # The dissipative rubber should lose appreciably more energy under the
    # same speed and phase distribution. These are isolated material probes.
    e = {k: row['fixed_disk']['mean_ratio'] for k, row in checks.items()}
    assert e['worn'] < e['loaded'] < e['native'] - .05
    assert e['native'] < e['light'] < 1.


class TraceCourt(_Court):
    """Read the target at the servo immediately before each mj_step."""

    def _aerodynamics(self):
        super()._aerodynamics()
        self.applied.append(self.data.ctrl[self._arm_ids[1][2]].copy())


@pytest.mark.parametrize('name', held.PROFILES)
def test_exact_delay_and_public_target(name):
    with closing(held.make_world(name, court_cls=TraceCourt)) as w:
        # Isolate the encoder and command channels from rendering.
        w.rgb = lambda: {side: np.zeros((144, 192, 3), dtype=np.uint8)
                         for side in ('left', 'right')}
        for _ in range(2):
            w.reset(bench.BENCH_SEED)
            w.arena.applied = []
            for tick in (1, 2):
                assert not w.step(bench.PULSE)
                x, q, target = w.observe()
                assert x is None and q.shape == target.shape == (6,)
                np.testing.assert_allclose(target, READY + tick * w.limits[0] * bench.PULSE)
            counts = np.maximum(0, np.arange(1, 17) - held.PROFILES[name].delay_steps)
            expected = READY + counts[:, None] * w.limits[0] * bench.PULSE / 8
            np.testing.assert_allclose(w.arena.applied, expected)
