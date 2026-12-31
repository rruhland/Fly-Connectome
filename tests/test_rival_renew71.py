import json

import numpy as np
import pytest
from scripts.continual import rival_renew71_score as audit
from scripts.continual.rival_renew71_score import ROOT, job, app, ROLES


def test_only_the_new_learning_switch_changes():
    from scripts.continual import intercept_games as native
    with pytest.raises(ValueError):
        with app.court("frozen"):
            pass
    with app.court("fixed") as (deck,practice,models,locked),native.context():
        assert len(deck["assessment"])==24
        a,b=[job.player(k,practice) for k in ROLES]
        assert a.retarget.writes and not b.retarget.writes
        assert a.player.mode==b.player.mode=="carry"
        assert job.state(a)==job.state(b)
        assert isinstance(app.learner(a,models),app.Controller)
        assert set(job.pins(app.update.sources()))<=set(locked)


def test_completed_and_replacement_serves():
    summary=json.loads(audit.REPORT.read_bytes())
    for role in ROLES:
        panel=summary["panels"][role]
        assert audit.histories(role)==panel["writes"]
        assert (panel["writes"][-1][-1]>0)==(role=="carry")
        for i,score in enumerate(panel["data"]["scores"]):
            g=job.read(ROOT/f"{role}-{i}.json.gz")["game"]
            n=0
            for p in g["points"]:
                assert p["opening_count"]==n
                n+=sum(m["near_landed"] for m in p["placements"]["delivered"])
                assert n==p["closing_count"]
            assert n==g["returns"]==score
            assert g["complete"] and p["reason"]=="arm_fault"
        assert panel["clearance"]["native"]["scores"]==panel["data"]["scores"]


def test_first_differences_and_early_effect():
    summary=json.loads(audit.REPORT.read_bytes())
    series={"previous":audit.previous(set())[0]}
    for role in ROLES:
        series[role]=[job.read(ROOT/f"{role}-{i}.json.gz")["game"] for i in range(24)]
    for k,games in series.items():
        panel=summary["panels"][k]
        assert audit.profile(games)==panel["profile"]
        assert panel["data"]["median"]==np.median([g["returns"] for g in games])
        if k!="carry":
            pair=audit.audit.pair(series["carry"],games)
            assert pair["rows"]==summary["paired"][k]["rows"]
            assert pair["net"]==summary["paired"][k]["early"]+summary["paired"][k]["late"]
    assert audit.grade(summary["panels"],summary["paired"])==summary["checks"]


def test_learning_requires_median_and_omission_and_support():
    def panel(n):
        return dict(data=dict(complete=24,scores=[n]*24,replies=.99,above_two=24,median=n),
                    cost={"unsupported":0},clearance={"games_affected":0})
    d=dict(carry=panel(6),fixed=panel(4),previous=panel(4))
    m=dict(fixed=dict(trim=2),previous=dict(net=1))
    assert audit.grade(d,m)["learning"] and audit.grade(d,m)["progression"]
    m["fixed"]["trim"]=0
    assert not audit.grade(d,m)["learning"]
    d["carry"]["data"]["scores"][7]=0
    assert not audit.grade(d,m)["progression"]
    d["carry"]["data"]["scores"][7]=6
    d["carry"]["clearance"]["games_affected"]=1
    assert not audit.grade(d,m)["progression"]


def test_attribution_uses_only_actions_on_a_common_prefix():
    from scripts.continual import rival_renew71_memory as m
    data=json.loads(m.OUT.read_bytes())
    assert job.pins(map(m.Path,data["pins"]))==data["pins"]
    for i,x in enumerate(data["rows"]):
        carry=job.read(ROOT/f"carry-{i}.json.gz")["game"]
        for k,path in [("fixed",ROOT/f"fixed-{i}.json.gz"),
                       ("previous",app.old.ROOT/f"carry-{i}.json.gz")]:
            other=job.read(path)["game"]
            change=audit.audit.score.first(carry,other)
            assert change==x[k]["change"]
            for option,r in x["variants"].items():
                assert m.relation(change,r,other)==x[k][option]
                if r:
                    u=carry["points"][r["point"]]["actions"][r["t"]]
                    assert r["alternative"]!=u[:5]
