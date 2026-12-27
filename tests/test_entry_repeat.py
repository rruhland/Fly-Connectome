import numpy as np
from scripts.continual import entry_repeat_score as score


def test_repeat_is_disjoint():
    a = score.pair.read(score.replay.RESULT)
    b = score.pair.read(score.RESULT)
    assert {r["seed"] for r in b["rows"]+b["holds"]}==set(range(187201,187229))
    assert not {r["seed"] for r in a["rows"]}&{r["seed"] for r in b["rows"]}
    assert all(score.trial.profile(i)[-1] is None for i in range(24,28))
    for i in range(0,24,4):
        profile = score.trial.profile
        assert profile(i)[2:]==profile(i+1)[2:]==profile(i+3)[2:]
        assert profile(i)[2:]!=profile(i+2)[2:]


def test_control_checks():
    archive = score.pair.read(score.RESULT)
    for r in archive["rows"]+archive["holds"]:
        assert all(not p["removed"] for p in r["proofs"])
        if r["i"]>=24:
            for k in ("join","landing"):
                a, = score.pair.read(score.trial.path(r["i"],k))
                assert a["level"] is None and not any(t["started"] for t in a["trace"])
        elif r["entry"] is not None:
            a,b = [score.pair.read(score.trial.path(r["i"],k))[0] for k in ("landing","join")]
            assert score.replay.first(a,b)==r["first"]>=r["entry"]
            assert len(r["proofs"])==2
        else:
            assert r["landing"]==r["join"] and len(r["proofs"])==1


def test_reproducible_panel_scores():
    d = score.pair.read(score.RESULT)
    for k,n,floor in (("join",41,39),("landing",43,43)):
        ref = score.compare.summary(d["rows"],k)
        assert (ref["n"],ref["floor"])==(n,floor)
        np.testing.assert_array_equal(ref["groups"],d["stats"][k]["groups"])
        assert ref["opening"]==0 and ref["median"]==2
    assert d["stats"]["join"]["matched"]["measured"]["jerk_per_speed"]>500


def test_long_runs_survive_timing_stress():
    d = score.pair.read(score.RESULT)
    long = [r for r in d["rows"] if r["join"]["n"]>=5]
    assert {r["seed"] for r in long}=={187205,187208}
    assert all(r["join"]["floor"]>=5 for r in long)
