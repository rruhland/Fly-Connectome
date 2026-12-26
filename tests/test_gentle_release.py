import numpy as np
from scripts.continual import gentle_release as study


def test_release_only():
    for i in range(142001,142037):
        drift,old = study.ORIGINAL(i)
        new,spin = study.launch(i)
        assert abs(old[0])>=17 and new==drift and spin.shape==(3,)
        assert not spin.any()
    with study.setting():
        assert study.base.original.launch==study.launch
        assert study.base.ROOT==study.ROOT
    assert study.base.original.launch==study.ORIGINAL


def test_initially_unspun_ball_acquires_spin():
    from scripts.continual.sliding_drop import slide
    velocity,w = slide(np.array([.1,.15,1.]),np.zeros(3),np.array([0.,0.,1.]),
                       np.zeros(3),2.,.2)
    assert np.linalg.norm(w)>0 and velocity[1]<.15
