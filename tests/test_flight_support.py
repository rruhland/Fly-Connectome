import numpy as np

from scripts.continual import flight_support as score


def test_soft_impact_supplies_no_credit():
    h = np.ones((2,1,6,5))
    h[0,0,:,0] = [.2,.14,.05,.16,.2,.1]
    h[1,0,:,0] = 0
    h[1,0,3:,1] = .0449
    h[0,0,4,1] = .0449
    credit = score.tally(h,2.)
    assert [credit[k][0,0] for k in ("primary","all","extra","beyond","rises")]==[1,2,1,1,3]
    assert credit["primary"][1,0]==0
    assert not score.tally(h,1.)["rises"].any()


def test_same_grade_if_ball_keeps_rising_with_enough_speed():
    h = np.ones((3,13,7,5))
    h[:,:,0,0] = 0.
    h[:,:,:,1] = .045
    credit = score.tally(h,np.inf)
    assert (credit["primary"]==6).all()
    assert not credit["extra"].any()


def test_replayed_controls_and_continuations():
    d = score.pair.read(score.RESULT)
    assert len(d["rows"])==120
    assert not any(r["still"]["nominal"]["all"] for r in d["rows"])
    for r in d["rows"]:
        for k in ("landing","join"):
            n = r[k]["nominal"]
            assert n["hard_extra"]<=n["beyond"]<=n["extra"]
            assert n["all"]==n["primary"]+n["extra"]<=n["rises"]
    assert {r["seed"] for r in d["rows"][-24:] if r["join"]["nominal"]["extra"]}=={187217,187218}
    assert sum(r["join"]["floor"]["hard_extra"] for r in d["rows"][-24:])==6
