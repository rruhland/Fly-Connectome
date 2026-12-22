import numpy as np

from scripts.continual.bounce_release import Descent
from scripts.continual.bounce_survey import Lens


def view():
    lens = Lens(np.array([320.,240.]),np.array([[1.,0,0],[0,0,-1.],[0,1.,0]]),
                np.array([0.,-.8,0.]),400.)
    return Descent(lens,np.zeros(3))


def test_vertical_onset_and_stationary_jitter():
    v = view()
    for i in range(10):
        assert not v.observe(i*.05,[320,125+i%2,10])
    assert v.observe(.50,[320,139,10])
    assert not v.observe(.55,[320,120,10])
    assert not v.observe(.70,[320,150,10])


def test_ignore_wrong_size_off_axis_and_missing():
    v = view()
    v.observe(0.,[320,120,10])
    for i,mark in enumerate(([320,140,15],[365,150,10],None,[320,180,10])):
        assert not v.observe(.05*(i+1),mark)
