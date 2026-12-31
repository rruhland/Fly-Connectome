from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import rival_field77_score as scorer
from scripts.continual.rival_field77_score import app,audit,job


def test_roster_is_distinct_and_pinned():
    roster=json.loads(app.DECK.read_bytes())["deck"]
    app.check(roster)
    a={r["id"] for r in roster["assessment"]}
    b=set(roster["continuation_ids"])
    assert len(a)==24 and len(b)==16 and a.isdisjoint(b)
    assert a|b==set(map(int,roster["fingerprints"]))
    assert scorer.selection(set())==json.loads(scorer.REPORT.read_bytes())["choice"]
    altered=deepcopy(roster)
    altered["assessment"].reverse()
    with pytest.raises(AssertionError):
        app.check(altered)
    with pytest.raises(ValueError):
        with app.court("other"):
            pass


def test_criterion_includes_support_and_online_gains():
    row=dict(complete=24,replies=.99,median=30,above_two=23,max=100,zeros=1)
    def test(**overrides):
        panels={k:dict(data=dict(row,median=28)) for k in app.ROLES}
        panels["carry"]=dict(data=dict(row,**overrides),cost={"unsupported":0},clearance={"games_affected":0})
        return scorer.grade(panels,{"reference":{"net":6},"frozen":{"trim":1}})
    assert all(test().values())
    for bad in (dict(max=99),dict(zeros=2),dict(replies=.989),dict(complete=23)):
        assert not test(**bad)["target"]
    assert not test(median=28)["carries"]
    assert not test(above_two=19)["interim"]


def test_no_restart_credit_no_reset_and_exact_replay():
    d=json.loads(scorer.REPORT.read_bytes())
    games={}
    for k,item in d["panels"].items():
        history=scorer.histories(k)
        assert history=={key:item[key] for key in history}
        assert history["writes"][0][0]==0 if k=="frozen" else history["writes"][-1][2]>0
        games[k]=rows=[]
        for i in range(24):
            g=job.read(app.ROOT/f"{k}-{i}.json.gz")["game"]
            assert g["complete"] and g["points"][-1]["reason"]=="arm_fault"
            earned=0
            for p in g["points"]:
                assert p["opening_count"]==earned
                earned+=sum(m["near_landed"] for m in p["placements"]["delivered"])
                assert p["closing_count"]==earned
            assert g["returns"]==earned
            rows.append(g)
        values=[g["returns"] for g in rows]
        assert item["data"]["scores"]==values==item["clearance"]["native"]["scores"]
        assert float(np.median(values))==item["data"]["median"]
        assert sum(n>2 for n in values)==item["data"]["above_two"]
        assert item["profile"]==scorer.previous.profile(rows)
        assert item["changes"]==audit.change(rows)
    for k in app.ROLES[1:]:
        contrast=audit.pair(games["carry"],games[k])
        assert all(d["paired"][k][key]==v for key,v in contrast.items())
    assert d["checks"]==scorer.grade(d["panels"],d["paired"])
