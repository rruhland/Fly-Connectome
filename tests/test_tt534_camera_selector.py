from unittest.mock import patch

import numpy as np

from scripts.experimental import tt534_action_rate_control as rate
from scripts.experimental import tt534_camera_selector as study


def test_first_and_following_are_stock_and_frozen_context_selects_between_them():
    actor = object.__new__(study.VisualSelector)
    actor.selected = 1
    actor.cue = (object(), object())
    for ctx in (0, 1):
        with patch.object(study.learned, "context", return_value=(ctx, 0.0)) as measure:
            for ordinal in range(6):
                actor.starts = [{}] * ordinal
                assert actor.DOSE == (.04 if ordinal % 2 and ctx == 1 else 0.)
            assert measure.call_count == 3


def test_blind_controller_draws_once_per_decision_and_never_on_reserved_receives():
    src = np.random.default_rng(719)
    expected = np.random.default_rng(719)
    cls = rate.player_class(src, .7)
    actor = object.__new__(cls)
    actor.ordinal = -1
    for i in range(8):
        actor.starts = [{}] * i
        value = .04 if i % 2 and expected.random() < .7 else 0.
        assert actor.DOSE == value
        assert actor.DOSE == value
    assert src.random() == expected.random()
