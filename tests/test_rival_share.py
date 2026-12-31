import json

import numpy as np
import pytest

from scripts.continual import rival_share as m, rival_share_select as score


def test_fourth_read_weight(monkeypatch):
    f=np.array([.22,.82,.53,.42,-2.,.18])
    z=np.array([.02,.02,-.01,.03,-.08,.03])
    assert m.K==m.optics.K
    for method in m.OPTIONS:
        np.testing.assert_array_equal(m.update(f,None,None,1.,method),f)
    monkeypatch.setattr(m.optics,"change",lambda a,b:(z.copy(),.5))
    np.testing.assert_array_equal(m.update(f,None,None,.4,"fixed"),f)
    np.testing.assert_allclose(m.update(f,None,None,.4,"unit"),f+.5*z)
    np.testing.assert_allclose(m.update(f,None,None,.4,"shared"),f+.2*z)
    np.testing.assert_allclose(m.update(f,None,None,.4,"opposite"),f-.2*z)
    np.testing.assert_allclose(sum(m.update(f,None,None,.4,k)-f
        for k in ("lateral","time","height")),.2*z)
    with pytest.raises(ValueError):
        m.update(f,None,None,.4,"later")


@pytest.mark.parametrize("shift",[[0,.9,0],[-.38,0,0],[.31,0,0],[0,0,-.5],[0.,0.,np.nan]])
def test_side_or_support_switch_does_not_change_move(monkeypatch,shift):
    f=np.array([.21,.86,.47,.23,-1.9,.12])
    monkeypatch.setattr(m.optics,"change",lambda a,b:(np.r_[shift,[0.,0.,0.]],1.))
    after=m.update(f,0,0,1.,"unit")
    np.testing.assert_array_equal(f,after)
    old=np.ones((35,5))
    assert m.answer(f,after,None,None,None,old) is old


@pytest.mark.parametrize("span",[7.,17.2,25.,55.])
def test_retain_prefix_and_compensate_without_clipping(span):
    a,b=np.random.default_rng(154).normal(scale=.03,size=(2,40,5))
    x=m.smooth(a,b,span)
    np.testing.assert_array_equal(x[:4],a[:4])
    np.testing.assert_allclose(x.sum(0),b.sum(0),atol=1.e-12)
    np.testing.assert_allclose(x[-1],b[-1])
    assert abs(m.smooth(a,b*300.,span)).max()<=.8


def test_pinned_choice_and_transfer():
    files=set()
    assert score.transfer(files)[1]=="unit"
    result=json.loads((score.ROOT/"summary.json").read_bytes())
    for name,delta in zip(("settle","next"),(1,2)):
        data=score.read(name,files)
        comparisons=result["panels"][name]["comparisons"]
        for key,g in comparisons.items():
            assert score.grade(data["rows"],key)==g
        fixed,updated=comparisons["fixed"],comparisons["unit"]
        assert updated["legal"][0]==fixed["legal"][0]+delta and not updated["lost"]
        assert updated["stable"]>fixed["stable"]
        assert comparisons["static"]["legal"][0]==comparisons["shared"]["legal"][0]
