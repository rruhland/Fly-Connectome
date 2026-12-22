import json

import numpy as np
import pytest

from scripts.continual.bounce_body import Body, UNIT
from scripts.continual.bounce_body_score import episode, report, ROOT


def test_only_executed_actions_can_train():
    b = Body()
    zero = np.zeros(5)
    u = np.linspace(-.01, .01, 5)
    b.observe(zero, zero, zero, zero)
    for _ in range(10):
        b.predict(u)
    b.observe(u, zero, zero, zero)
    assert b.n == 0
    b.commit(u)
    with pytest.raises(RuntimeError):
        b.commit(u)
    b.reset()
    b.observe(zero, zero, zero, zero)
    assert b.n == 0
    b.commit(u)
    np.testing.assert_allclose(b.observe(u, u, zero, u), u)
    assert b.n == 1
    b.reset()
    b.observe(zero, zero, zero, zero)
    assert np.linalg.norm(b.predict(u)-u) < np.linalg.norm(u)
    assert np.all(b.leverage(u) >= 0)
    with pytest.raises(ValueError):
        b.commit(np.full(5, np.nan))


def test_earlier_encoder_schedule():
    q = np.arange(7)[:, None]*np.ones((1,5))*UNIT
    ref = 2*q
    rows = list(episode(q,ref))
    assert len(rows) == 3
    for i, (obs, issued, movement) in enumerate(rows):
        np.testing.assert_array_equal(obs.q, q[max(0,2*i-1)])
        np.testing.assert_allclose(obs.ref, ref[2*i])
        np.testing.assert_allclose(issued, 2*UNIT)
        np.testing.assert_allclose(movement, UNIT if not i else 2*UNIT)


def test_evidence_from_public_inputs():
    expected = json.loads((ROOT/"results.json").read_text())
    actual = report()
    assert actual["training_exchanges"] == 1149
    assert actual["hashes"] == expected["hashes"]
    for role, metrics in actual["means"].items():
        assert metrics == pytest.approx(expected["means"][role])
    assert actual["effects"] == pytest.approx(expected["effects"])
    assert actual["passed"]
    assert actual["effects"]["error"] > actual["effects"]["zero"]
