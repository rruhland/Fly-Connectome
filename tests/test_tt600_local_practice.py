import numpy as np

from scripts.experimental import tt600_local_practice as practice


CAL = {"scale":[1.,1.],"bandwidth":.25}
LAW = [[.68,0.,0.,0.,0.]]*2


def test_first_exit_skips_feed_and_excludes_second_rally():
    events = [dict(kind="legal_return",time=t,side=s) for t,s in
              [(.3,1),(.85,-1),(1.7,1),(2.1,-1)]]
    obs = [dict(t=t) for t in [40,55,66,102,127]]
    assert practice.sample_exit(events,obs) == obs[:3]
    assert practice.sample_exit(events[:2]+[dict(kind="point",time=1.05)],obs) == obs[:2]


def test_distinct_confirmation_and_frozen_support():
    cells = []
    def query(x,ticket=LAW):
        return practice.choose(cells,[x,0],"directional",ticket,CAL)
    practice.update(cells,query(0),None,False,0)
    assert not cells
    for _ in range(2):
        practice.update(cells,query(0),1.,False,0)
    assert query(0,None)["law"] is None
    assert query(.1)["mode"] == "confirm"
    practice.update(cells,query(.1),1.,True,0)
    assert query(.2,None)["law"] == LAW
    assert query(1,None)["law"] is None
    assert len(cells) == 1
    practice.update(cells,query(.1),0.,False,.23)
    assert query(.1,None)["law"] == LAW
    practice.update(cells,query(.1),0.,False,.21)
    assert query(.1,None)["law"] is None


def test_fault_reversal_and_optical_refinement_are_directional_only():
    cells = []
    def query(role="directional"):
        return practice.choose(cells,[0,0],role,LAW,CAL)
    practice.update(cells,query(),0,False,.4)
    assert query()["law"] == np.negative(LAW).tolist()
    assert query("blind")["law"] == LAW
    practice.update(cells,query(),0,False,.1)
    assert query()["mode"] == "refine"
    assert np.allclose(query()["law"], LAW)
    assert query("blind")["mode"] == "explore"
