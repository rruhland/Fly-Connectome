import numpy as np

from scripts.experimental.tt554_optical_arbitration import channel, select


def test_accepted_image_uses_only_visible_disagreements():
    prior = np.array([0., -.5, 1., .5, -3., -1.])
    allow = {"turn": True, "displaced": True}
    perturbed = prior.copy()
    perturbed[0] += .002
    assert not select(prior, perturbed, True, allow)
    perturbed[5] *= -1
    assert channel(prior, perturbed) == "turn"
    assert select(prior, perturbed, True, allow)
    assert not select(prior, perturbed, False, allow)


def test_missing_stock_can_only_use_an_actually_accepted_image():
    image = np.array([0., -.5, 1., .5, -3., -1.])
    assert select(None, image, True, {})
    assert not select(None, None, False, {})
