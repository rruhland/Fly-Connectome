from unittest.mock import patch

import numpy as np

from scripts.experimental import tt553_preference_fit as incumbent
from scripts.experimental import tt577_joint_atlas as atlas


class Nominal:
    def __init__(self, role):
        self.onsets = []
        self.cpu = 0.
        self.fallback = 0

    def command(self, x, q, ref, stride, lo, hi):
        return np.array([.1, -.1, .1, -.1, .1, 0.])


def test_unsupported_atlas_retains_and_does_not_sample_reward():
    q = np.r_[atlas.READY, -.1]
    step = np.full(6, .0866)
    lo, hi = q - .3, q + .3
    x = np.array([0., -.54, .86, .1, -3.2, .3])
    with (patch.object(incumbent, 'Player', Nominal),
          patch.object(atlas, 'route', return_value=(1, .4)),
          patch.object(atlas, 'in_support', return_value=False)):
        actor = atlas.Player('atlas', {})
        x0 = x.copy()
        x0[1] = -.4
        out = actor.command(x0, q, q, step, lo, hi)
        np.testing.assert_array_equal(out, Nominal('learned').command(x, q, q, step, lo, hi))
        np.testing.assert_array_equal(actor.command(x, q, q, step, lo, hi), out)
        np.testing.assert_array_equal(actor.command(None, q, q, step, lo, hi), out)
        assert actor.windows[0]['supported'] is False
        assert actor.changed == 0


def test_coordinated_chart_is_chosen_once_per_observed_receive():
    q = np.r_[atlas.READY, -.1]
    limit = np.full(6, .0866)
    lo, hi = q - .3, q + .3
    x = np.array([0., -.54, .86, .1, -3.2, .3])
    with (patch.object(incumbent, 'Player', Nominal),
          patch.object(atlas, 'route', side_effect=[(1, .4), (2, .8)]) as choose,
          patch.object(atlas, 'in_support', return_value=True),
          patch.object(atlas, 'predict', return_value=np.zeros((1, 5)))):
        actor = atlas.Player('atlas', {})
        a = actor.command(x, q, q, limit, lo, hi)
        x[1] = -.72
        b = actor.command(x, q, q, limit, lo, hi)
        assert choose.call_count == 1
        assert actor.state == 1
        np.testing.assert_array_equal(a, b)
        assert actor.changed == 2
        x[4] = .9
        actor.command(x, q, q, limit, lo, hi)
        x[4] = -3.1
        actor.command(x, q, q, limit, lo, hi)
        assert choose.call_count == 2
        assert actor.state == 2
