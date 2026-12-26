from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.juggling_review import compare, optical, tangent


@pytest.mark.parametrize("angles", [(0., 0.), (.07, -.11)])
def test_two_contact_decomposition(angles):
    def frame(a):
        return np.array([0., np.sin(a), np.cos(a)])

    n, m = map(frame, angles)
    outgoing = np.array([0., .1, 1.])
    previous = np.array([0., .05, .12])
    current = np.array([0., -.04, .23])
    incoming = outgoing - np.array([0., 0., 2.])
    rotation = (previous-outgoing) @ tangent(n)
    impulse = -.4*((incoming-current) @ tangent(m)+rotation)*tangent(m)
    a = SimpleNamespace(normal=n, surface=previous, outgoing=outgoing, slip=0.)
    b = SimpleNamespace(normal=m, surface=current, incoming=incoming,
                        outgoing=incoming + 2.2*m + impulse, normal_y=2.2*m[1], slip=0.)
    parts = compare(a, b)
    assert parts['residual'] == pytest.approx(0., abs=1e-12)
    if angles == (0., 0.):
        assert parts['tangent'] == pytest.approx(.4*(-.04-.05))
    else:
        assert abs(parts['pitch']) > .01


def test_cues_do_not_use_later_face_frames():
    down = dict(now=.22, frames=[[.168, [320., 240., 76.]], [.2, None]],
                samples=[dict(t=.70, z=0., vz=-1.)])
    up = dict(now=.25, frames=[[.232, [322., 240., 76.]]],
              samples=[None, dict(t=.732, z=.02, vz=.7)])
    assert optical([down]) == []
    assert optical([down, up]) == [(.25, pytest.approx(.002/.064))]
    assert optical([down, dict(up, frames=[]), up]) == [(.25, None)]
