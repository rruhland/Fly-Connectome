import numpy as np
from scripts.continual import tool_coordinates as coords, free_posture, early_flex, switch_memory as study


def test_translation_zero_recovers_original_writes():
    baseline = coords.trial.build('none', None)
    translated = coords.build('online', 0.)
    for i in range(60):
        q = np.array([.001*i, -.8, -.6, .7, .03])
        x = None if i%2==0 or i<5 else np.array([0., -.99, 1.41-.005*i, .1, .1, -.3])
        np.testing.assert_array_equal(baseline(x, q), translated(x, q))


def test_early_activation_and_write_limit():
    q = np.zeros(5)
    plus, minus = [coords.Coordinates('online', s) for s in (6., -6.)]
    u, v = [driver.step(None, q) for driver in (plus, minus)]
    assert u[4] < 0 and v[4] > 0 and not u[:4].any()
    np.testing.assert_array_equal(u, -v)
    assert abs(plus.sent[4]) <= 8*coords.test.interface.pulses.PERIOD
    assert not plus.step(None, q).any()


def test_free_readout_does_not_depend_on_home():
    a, b = [free_posture.build('free').__self__.player for _ in range(2)]
    for agent in (a, b):
        q = np.zeros(5)
        agent.step(None, q)
        agent.update((10, np.zeros(2), np.array([.2, .3, -1.6])))
    a.rest = np.ones(5)
    np.testing.assert_array_equal(a.read(q), b.read(q))


def test_low_cue_interventions_are_local():
    u = np.zeros((46, 5))
    stride = np.full(5, .08)
    regular = early_flex.options(u, stride, [0, 1.1, .4, 0, 0, -.1])
    np.testing.assert_array_equal(regular, u[None])
    probes = early_flex.options(u, stride, [0, .92, .4, 0, 0, -.1])
    assert not probes[:, 27:].any() and not probes[:, :, [0, 1, 2, 4]].any()
    np.testing.assert_allclose(probes[:, :19, 3].sum(1)*.08, np.array(early_flex.CHANGES)[:, 0])
    np.testing.assert_allclose(probes[:, 19:, 3].sum(1)*.08, np.array(early_flex.CHANGES)[:, 1])


def test_missing_data_and_abrupt_change():
    model = study.Segments()
    assert model.update(None)==0.
    first = model.update(6.)
    np.testing.assert_allclose(first, 6.*64/(64+.75**2))
    assert model.update(None) == first
    for _ in range(12):
        model.update(6.)
    assert model.update(-6.) < -5.
    np.testing.assert_allclose(model.weights.sum(), 1.)
    assert np.isfinite(model.var).all()
