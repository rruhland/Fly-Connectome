import numpy as np
from scripts.continual import short_flight_score as score


def test_reversal_and_holds():
    profile = score.study.profile
    for i in range(0,24,4):
        assert profile(i)[2:]==profile(i+1)[2:]==profile(i+3)[2:]
        assert profile(i)[2:]!=profile(i+2)[2:]
        assert abs(profile(i)[4]-profile(22-i)[4])<.028
    assert all(profile(i)[4] is None for i in range(24,28))
    assert all(174<=profile(i)[1]<=248 for i in range(28))


def test_fixed_and_online_differ_only_in_freeze():
    a,b = map(score.study.law,score.ROLES)
    assert a["polarity"]==0 and b["freeze"] and a==dict(b,freeze=False)


def test_all_starts_counted():
    d = score.pair.read(score.RESULT)
    assert [r["seed"] for r in d["rows"]+d["holds"]]==list(range(188401,188429))
    assert all(h["first"]["fixed"] is None for h in d["holds"])
    assert all(not any(x["removed"] for x in r["receipts"].values()) for r in d["rows"]+d["holds"])
    assert d["optics"]["activated"]==22 and d["optics"]["pairs"]==19


def test_matches_the_short_window_but_not_image_direction():
    d = score.pair.read(score.RESULT)
    a,b = d["optics"],d["desk"]
    assert a["long"]*2<a["pairs"]
    assert abs(a["period"][2]-b["period"][2])<40
    assert b["positive"]==b["pairs"] and a["positive"]<a["pairs"]/2


def test_verified_no_entry_and_equal_nominal():
    d = score.pair.read(score.RESULT)
    assert d["stats"]["fixed"]["different"]==19
    for r in d["rows"]:
        assert r["online"]["n"]==r["fixed"]["n"]
        assert r["online"]["switch"] is None
    for k in score.ROLES:
        s = d["stats"][k]
        np.testing.assert_array_equal(s["reach"][:3],[8,1,0])
        assert s["n"]==9 and s["strong"]==5


def test_cached_raw_pitch_provenance():
    d = score.pair.read(score.RESULT)
    for r in d["rows"]:
        a, = score.pair.read(score.study.path(r["i"],"online"))
        assert a["seed"]==r["seed"]
        np.testing.assert_array_equal(r["state"],score.old.audit.initial(a)["table"])
