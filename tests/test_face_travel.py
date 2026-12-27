import pytest
from scripts.continual import face_travel as travel


def test_no_extrapolation():
    q = [[0.,0.,0.],[0.,0.,1.]]
    assert travel.shift([1.,2.],q,[0.,1.]) is None
    assert travel.shift([1.,2.],q,[1.5,2.1]) is None
    with pytest.raises(ValueError):
        travel.shift([1.,1.],q,[1.,1.])


def test_rigid_translation_and_axis():
    q = [[5.,4.,6.],[6.,4.,6.]]
    assert .098<travel.shift([1.,2.],q,[1.,1.5])<.101
    assert travel.shift([1.,2.],q[::-1],[1.5,2.])<0.


def test_missing_face_means_no_label():
    d = travel.pair.read(travel.RESULT)
    assert d["groups"]["desk"][1]==dict(seed=52,measurement=None)
    assert d["stats"]["desk"]["40"]["available"]==7


def test_exposure_check_no_mistaken_contacts():
    d = travel.pair.read(travel.RESULT)
    for panel in ("short","fresh","earlier"):
        assert d["exposure"][panel]["outside"]==0
        t = d["stats"][panel]["mid"]
        assert t["corrected"]["mae"]<min(.25,t["original"]["mae"])
        assert t["corrected"]["worse"]>0
    assert d["stats"]["short"]["10"]["corrected"]["mae"]>.25


def test_real_positive_drift_persists_under_both_polarities():
    d = travel.pair.read(travel.RESULT)
    for s in d["stats"]["desk"].values():
        assert all(s[m]["positive"]==7 and s[m]["median"]>.5 for m in ("original","corrected","opposite"))
