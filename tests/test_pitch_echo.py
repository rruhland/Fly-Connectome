import json

import numpy as np
import pytest

from scripts.continual import pitch_echo_score as score
from scripts.continual.pitch_echo_score import delivery, live, paired, policy, probe


def test_readout_is_unforced_and_freezes_inactive_rows():
    with pytest.raises(ValueError):
        policy.Readout(np.full(policy.DIM, np.nan), 1)
    p = probe.models()["memory"][0]
    controller = policy.Readout(p, 2)
    w = np.zeros((2, 3 * policy.rates.WIDTH))
    q = np.zeros((2, 3))
    errors = np.array([.065, .065])
    v = np.zeros(2)
    assert not controller.apply(w, q, q, q, q, errors, v, np.ones(2, bool)).any()
    active = np.array([True, False])
    y = controller.apply(w, q, q, q, q, errors - .01, v, active)
    assert controller.state[0].any() and not controller.state[1].any()
    np.testing.assert_array_equal(y.reshape(2, 3, -1)[:, :, 1:], 0.)
    assert not w.any()
    frozen = controller.state.copy()
    controller.apply(w, q, q, q, q, errors, v, np.zeros(2, bool))
    np.testing.assert_array_equal(frozen, controller.state)


def test_erasing_memory_preserves_first_correction_only():
    v = np.zeros((1, 3))
    w = np.zeros((1, 3 * policy.rates.WIDTH))
    a, b = [policy.Readout(p, 1, r) for name, (p, r) in probe.models().items()
            if name in ("memory", "erase")]
    args = (w, v, v, v, v, np.array([.03]), np.array([.9]), np.ones(1, bool))
    np.testing.assert_array_equal(a.apply(*args), b.apply(*args))
    assert abs(a.apply(*args) - b.apply(*args)).max() > .001


def test_batch_and_singleton_commands_agree():
    data = probe.work.pool("pilot", 202650, 39)
    for p, recursive in (probe.models()[k] for k in ("memory", "static", "stock")):
        many = probe.fit.simulate(data.take([0, 4, 9]), p, recursive, trace=True)
        single = probe.fit.simulate(data.take([4]), p, recursive, trace=True)
        for x, y in zip(many, single, strict=True):
            np.testing.assert_array_equal(x[1], y[0])


def test_first_two_drops_reissued_and_carried():
    data = delivery.read(paired.PATH)
    config = probe.models()
    for name in ("memory", "static", "stock"):
        actor = live.prior.player("curve")
        world = paired.room(8)
        for j, old in enumerate(data["groups"][8]["history"][name][:2]):
            result = paired.play(config[name], actor, world, j)
            for k in ("command", "hits", "power", "strict", "measured", "reading"):
                assert json.loads(json.dumps(result[k])) == old[k]
            actor = live.prior.advance(actor, result)
            assert actor.save() == old["after"]


def test_regrade_first_attempt_control_and_displaced_wins():
    data = delivery.read(paired.PATH)
    for block in data["groups"]:
        history = block["history"]
        assert history["frozen"][0]["command"] == history["memory"][0]["command"]
        assert all(t["before"] == t["after"] for t in history["frozen"])
    results = score.responsive(data)
    assert results == json.loads(score.OUT.read_text())["paired"]
    assert results["static"]["reaches"][:3] == [60, 33, 19]
    assert len(results["static"]["versus"]["gained"][1]) == 3
    assert not results["static"]["versus"]["lost"][1]
    assert len(results["static"]["versus"]["lost"][2]) == 2
