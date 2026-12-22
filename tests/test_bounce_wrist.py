import numpy as np
import pytest

from scripts.continual.bounce_survey import Lens
from scripts.continual.bounce_wrist import attach, estimate, mono


class Arm:
    sign = (1,1)

    def pose(self, q):
        return np.array([[0.,0.,q[1],0.,0.,1.]])


def test_wrist_moves_with_encoder():
    lens = Lens(np.zeros(2),np.eye(3),np.array([.1,0.,0.]),400.)
    hand = attach(lens, Arm(), [np.pi/2,.2,-.2,0.,0.])
    assert hand.origin == pytest.approx([0.,.1,.2])
    assert hand.ray([0.,0.]) == pytest.approx([0.,0.,1.])


def test_clipped_fallback_and_scale():
    lens = Lens(np.zeros(2),np.eye(3),np.zeros(3),400.)
    ball = [0.,0.,8.]
    value = estimate(lens,lens,ball,None)
    assert value["hand"] is None
    assert value["fused"] == pytest.approx([0.,0.,np.sqrt(1+.02**2)])
    assert estimate(lens,lens,None,ball)["fused"] == pytest.approx(mono(lens,ball))
    assert estimate(lens,lens,None,None)["fused"] is None
