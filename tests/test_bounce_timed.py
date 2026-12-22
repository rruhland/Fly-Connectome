import numpy as np
import pytest

from scripts.continual.bounce_timed import Timed, Exchange


def test_fit_exposure_clock_and_ignore_duplicate():
    flight = Timed()
    for i in range(5):
        t = i*.05
        flight.stamp = t
        x = [.1*t,.0,.36-4.905*t*t]
        packet = flight.update(60*t+4,x,0.)
        assert flight.update(60*t+5,x,0.) is None
    assert flight.count == 5
    assert packet[0]/60 == pytest.approx(np.sqrt(.36/4.905))
    assert packet[1][0] == pytest.approx(.1*packet[0]/60)


def test_exchange_tracks_expiry_and_never_resumes():
    trace = []
    def step(x,q):
        trace.append(q[0])
        return np.zeros(5)
    session = Exchange(step)
    for i in range(16):
        session.step(1 if i==4 else None,np.full(5,i),1/60)
    assert session.stop == 11 and trace[:5] == [0,0,1,1,3]
    session.step(1,np.zeros(5),14/60)
    assert trace[-1] == 9 and session.stop == 11
