from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_lag import Lag, WIDTH, impulse, compensate


def test_measure_response_delay_without_lookahead():
    rng = np.random.default_rng(67)
    commands = rng.normal(0, .005, (20, 5))
    zero = np.zeros(5)
    model = Lag(np.eye(WIDTH)[0])
    with pytest.raises(ValueError):
        model.commit(zero)
    q = zero.copy()
    for i, u in enumerate(commands):
        model.observe(q)
        model.commit(u)
        if i >= 2:
            q += commands[i-2]
    assert model.lead == pytest.approx(4, abs=.01)
    with pytest.raises(ValueError):
        model.commit(zero)
    model.reset()
    model.observe(q)
    with pytest.raises(ValueError):
        model.observe(q)
    with pytest.raises(ValueError):
        impulse([])


def test_preserve_flight_time_on_read():
    player = SimpleNamespace(tick=6, deadline=10)
    player.read = lambda q: player.deadline
    compensate(player, lambda: 6, taper=True)
    assert player.read(None) == 8
    assert player.deadline == 10
