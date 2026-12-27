from hashlib import sha256
import json
import gzip
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import low_deceleration as actor

ROOT = Path("artifacts/cl1896_low_deceleration")


def saved(name):
    return json.loads(gzip.decompress((ROOT/(name+".json.gz")).read_bytes()))


PRIOR = dict(speed=dict(carry=100.,reset=-10.),position=1.)
READS = [(t,[0.,0.,0.]) for t in range(-100,251,5)]
MARKS = [(0.,-10.,8.,.1),(100/3,22.,4.,0.),(200/3,54.,2.,.1),(100.,86.,2.5,.4)]


def test_deceleration_can_precede_confirmation_without_borrowing_it():
    a = actor.decide(MARKS[:3],READS,PRIOR)
    b = actor.decide(MARKS,READS,PRIOR)
    assert "rise" not in a
    assert a["slow"] == b["early"] and a["mixed"] == b["mixed"]
    assert a["slow"]["read"] < b["rise"]["read"]
    assert b["rise"]["speed"] == pytest.approx(20.*.3/.032)
    assert a["slow"]["speed"] > a["mixed"]["speed"]
    assert b["stale"]["speed"] == 100. and b["position"]["speed"] == 0.


def test_no_activation_no_permission_and_bad_order():
    assert actor.decide(MARKS,READS,None) == {}
    assert set(actor.decide(MARKS[:1],READS,PRIOR)) == {"activation"}
    with pytest.raises(ValueError):
        actor.decide(MARKS[::-1],READS,PRIOR)


def test_fallback_keeps_first_rise_read():
    marks = [*MARKS[1:]]
    d = actor.decide(marks,READS,PRIOR)
    assert "slow" not in d and d["early"] == d["rise"] == d["mixed"]
    assert "rise" not in actor.decide(marks,READS[:3],PRIOR)


def test_same_prefix_across_interventions_and_no_retroactive_change():
    x = np.zeros((10,35))
    events = actor.decide(MARKS,READS,PRIOR)
    requests, starts = actor.commands(x, events, np.ones((3,6)))
    assert starts["early"]==2 and starts["rise"]==3 and starts["late"]==4
    for name, tape in zip(actor.ROLES,requests,strict=True):
        assert (tape[:starts[name]] == 0).all()
        assert (tape[:,:2] == 0).all()
        if starts[name] is not None:
            assert (tape[starts[name]+4:] == 0).all()
    np.testing.assert_allclose(requests[actor.ROLES.index("rise")],-requests[actor.ROLES.index("mirror")])


def test_replay_and_command_causality():
    d = saved("results")
    assert len(d["rows"])==60
    assert sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest()==d["pins"][str(ROOT/"PROTOCOL.md")]
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v
               for k,v in d["pins"].items() if ":" not in k)
    for r in d["rows"]:
        for name in ("rise","early","low","activation"):
            t = r[name]
            if t["first"] is not None:
                assert t["first"] >= round(.03*r["events"][name]["read"])+r["start"]+1
            m = t["change"]
            if m and not m["issue"]:
                np.testing.assert_array_equal(m["delta"],[0.,0.])
            if m and m["moved"]:
                assert m["issue"]


def test_exposure_comparison_and_missing_desk_labels():
    d = saved("summary")
    a, desk = d["optics"]["all"],d["optics"]["desk"]
    assert a["rise"]["n"] == 52 and a["rise"]["right"] == 49
    assert a["slow"]["n"] == a["slow"]["earlier"] == 36
    assert desk["rise"]["calls"]==8 and desk["rise"]["n"]==7
    assert desk["rise"]["lead"] == pytest.approx(96.25)


def test_fixed_clock_reach_is_small_despite_write_changes():
    stats = saved("summary")["motion"]["all"]
    assert stats["rise"]["issue"]==38 and stats["rise"]["moved"]==3
    assert stats["rise"]["depth"][2]<.32
    assert all(stats[k]["ever"]==0 for k in ("rise","early","positive","negative","plus","minus"))
    assert stats["activation"]["mm"]==8
    assert stats["activation"]["gains"]==stats["activation"]["losses"]==1
