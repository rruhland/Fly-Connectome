import numpy as np
import pytest
from scripts.continual.separation import Clearance, Flank
from scripts.continual.separation_panel import Offer


def test_gravity_matched_carry_preserves_early_vertical_path():
    free, held = [Offer(71720,k) for k in ('drop','gravity')]
    for t in (.0, .03, .12):
        a,b = free.sample(t), held.sample(t)
        assert a.ball[2] == b.ball[2]
        assert b.fingers[2] == b.ball[2]
        if t>0:
            assert a.fingers[2] > a.ball[2]


def test_support_loss_is_missing_not_a_stationary_tip():
    im = np.full((160,200,3), 105, np.uint8)
    im[0:69,120:130] = [180,197,150]
    flank = Flank(im, 100, 68, 20, 1)
    assert flank.valid
    moved = im.copy()
    moved[69:85,120:130] = im[0,120:130]
    assert flank.locate(moved, 1.5)-flank.origin == 16
    assert flank.locate(np.full_like(im, 105), 2.) is None


def test_future_and_missing_images_cannot_release():
    pytest.importorskip('cv2')
    gate = Clearance()
    row = dict(stamp=.03, ball=None, face=None, image=None)
    with pytest.raises(ValueError):
        gate.observe(row, None, .02)
    with pytest.raises(ValueError):
        gate.observe(row, dict(stamp=.06,ball=None), .05)
    assert not gate.observe(row,None,.05)['allowed']
