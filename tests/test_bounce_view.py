import numpy as np
import pytest

from scripts.continual.bounce_view import View


def track(scale=640., angle=.76):
    down = np.array([np.cos(angle), np.sin(angle)])
    for i in range(22):
        t = i/30
        height = .5*9.81*t*(.4-t) if t < .4 else (t-.4)*(1.6-4.905*(t-.4))
        yield t, (*([320, 240]-scale*height*down), scale*.020)


@pytest.mark.parametrize("angle", [0., 1., 2.7])
def test_impact(angle):
    view = View()
    for t, p in track(angle=angle):
        result = view.observe(t,p)
        if t < .45:
            assert result is None
    assert view.contacts == 1
    assert view.contact == pytest.approx([320.,240.])
    assert np.linalg.norm(view.gravity) == pytest.approx(640*9.81)
    assert result[2]+t == pytest.approx(.4+1.6/4.905)


def test_dropout():
    view = View()
    for t,p in list(track())[:8]:
        view.observe(t,p)
    assert view.predict(t+.03) is not None
    view.observe(t+.05,None)
    assert view.arc.time == t
    assert view.predict(t+.15) is None
    view.observe(t+.15,None)
    assert view.arc is None and view.contact is None


def test_stationary():
    view = View()
    for i in range(200):
        view.observe(i/20,(130,120,15))
    assert view.gravity is None and view.contacts == 0
    with pytest.raises(ValueError):
        view.observe(1.,(130,120,15))
