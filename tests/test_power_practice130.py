"""Offline envelopes, public reissue, activation and independent scoring."""
import json
import numpy as np
import pytest

from scripts.continual import power_practice130_score as grade
from scripts.continual.power_practice130_panel import (simulated,feedback,fast,ROOT,
                                  recipe,materials,output,delivery)


def test_trials_do_not_change_default_limits():
    from scripts.continual import field_rates
    zeros=np.zeros(3)
    full=np.full(3,82.)
    prior=feedback.Session.predict
    baseline=field_rates.bound
    for pair in (fast.MIDDLE,fast.HIGH,fast.OLD):
        with simulated(pair):
            np.testing.assert_array_equal(field_rates.bound(full,zeros,zeros),[pair[1]]*3)
            rate=ref=zeros
            for direction in (1,-1,1):
                for j in range(18):
                    new=field_rates.bound(full*direction,ref,rate)
                    assert np.max(abs(new))<=pair[0] and np.max(abs(new-rate))<=pair[1]
                    ref,rate=ref+new,new
                    assert np.max(abs(ref))<=34
                np.testing.assert_array_equal(ref,[34*direction]*3)
        assert field_rates.bound is baseline and feedback.Session.predict is prior
    with pytest.raises(ValueError):
        with simulated((18,9)):
            pass


def test_expiry_is_immediate_and_preserves_position():
    u=np.zeros((60,5))
    grade.check(u,60,0,fast.HIGH)
    u[10:,1]=7
    assert grade.check(u,10,11,fast.HIGH)==7
    with pytest.raises(ValueError):
        grade.check(u,10,11,fast.MIDDLE)
    with pytest.raises(ValueError):
        grade.check(u,11,12,fast.HIGH)
    u[15:,1]=5
    with pytest.raises(ValueError):
        grade.check(u,10,11,fast.HIGH)


def test_first_realization_and_unsupported_roles():
    models,old,params=materials(set())
    with pytest.raises(ValueError):
        recipe("other",models,old)
    r=delivery.read(output(0))["groups"]
    assert r["carry"][0]["command"]==r["reset"][0]["command"]
    n=grade.redo("carry",r["carry"][:8],models,old,params,[0])
    assert n==480


def test_physical_experience_changes_issued_references():
    d=delivery.read(output(160))["groups"]
    a,b=d["carry"],d["reset"]
    assert any(x["command"]!=y["command"] for x,y in zip(a,b,strict=True))
    assert any(x["trace"]!=x["retained"] for x in a)
    for i in range(0,64,8):
        assert a[i]["command"]==b[i]["command"]
    assert all(x["trace"]==x["retained"] for x in b)


def test_heldout_aggregate_and_cost():
    data=json.loads(grade.OUT.read_bytes())
    assert data["pins"]==delivery.pins(map(grade.Path,data["pins"]))
    assert data["screen"]["offers"]==3072
    assert sum(x["reads"] for x in data["panels"].values())==60*(2*9*64+5*32)
    for name,panel in data["panels"].items():
        for key,group in panel["stats"].items():
            assert group["all"]["started_before_contact"]==0
            assert panel["motion"][key]["peak_joint"][-1]<=100.0001
            assert all(a>=b for a,b in zip(group["all"]["combined"],group["all"]["combined50"]))
