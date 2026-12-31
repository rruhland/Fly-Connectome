from copy import deepcopy
import json
import numpy as np
import pytest

from scripts.continual import rival_stride63_score as score
from scripts.continual.rival_stride63_score import study,job,prior


def test_enrollment_and_protected_indices():
    deck=json.loads(study.DECK.read_bytes())["deck"]
    study.check(deck)
    first={v["id"] for v in deck["assessment"]}
    rest=set(deck["continuation_ids"])
    assert len(first)==24 and len(rest)==16 and not first & rest
    assert first|rest==set(map(int,deck["fingerprints"]))
    altered=deepcopy(deck)
    altered["assessment"].reverse()
    with pytest.raises(AssertionError):
        study.check(altered)
    with pytest.raises(ValueError):
        with study.court("other"):
            pass


def test_exact_historical_reissue():
    expected=json.loads((study.ROOT/"public.json").read_bytes())["full"]
    assert sum(d["wide"] for d in expected.values())==124
    for k in expected:
        assert study.archive.check(k,set())==expected[k]


def test_carry_cold_controls_and_once():
    read=study.live.vision
    packet=[.22,-.28,1.,-.13,-3.3,-.7]
    tracker=study.live.Track(read.Readout(),True)
    frozen=study.live.Track(read.Readout(),False)
    state=frozen.signature()
    for arm in [tracker,frozen]:
        for i in range(5):
            if i==4:
                assert arm.forecast(i,packet) is not None
            f=[.21,1.,.43,0.,-3.,.02] if not i else None
            arm.observe(i,packet,f)
        assert arm.signature()==state
        for i in range(5,10):
            arm.observe(i,[.21,-1.21,.915,.13,-3.1,.46])
        assert arm.live is None
        arm.clear()
    assert tracker.map.n==1 and tracker.signature()!=state
    assert frozen.signature()==state


def test_each_complete_streak_and_memory_continuity():
    report=json.loads(score.REPORT.read_bytes())
    assert score.selection(set())==report["choice"]
    series={}
    for role in study.ROLES:
        games=[]
        for i in range(24):
            rec=job.read(study.ROOT/f"{role}-{i}.json.gz")
            assert (rec["i"],rec["role"])==(i,role)
            if i:
                assert rec["before"]==latest
            latest=rec["after"]
            if role=="frozen":
                assert rec["before"]==latest
            assert ("transit" in latest)==(role!="reference")
            g=rec["game"]
            assert g["complete"] and g["points"][-1]["reason"]=="arm_fault"
            n=0
            for p in g["points"]:
                assert p["opening_count"]==n
                n+=sum(m["near_landed"] for m in p["placements"]["delivered"])
                assert n==p["closing_count"]
            assert n==g["returns"]
            games.append(g)
        series[role]=games
        item=report["panels"][role]
        assert [g["returns"] for g in games]==item["data"]["scores"]
        assert [prior.activations(g) for g in games]==item["triggers"]
        assert score.change(games)==item["changes"]
        assert item["data"]["median"]==np.median(item["data"]["scores"])
    for role in study.ROLES[1:]:
        assert score.pair(series["carry"],series[role])==report["paired"][role]


def test_no_target_for_fewer_than_24_or_missing_geometry():
    base=dict(complete=24,median=30,zeros=1,max=101,above_two=23,replies=.99)
    def test(x=base,overlaps=0,unsupported=0):
        return prior.grade(x,{"median":15},{"trim":1},overlaps,unsupported)["target"]
    assert test()
    assert not test(dict(base,complete=23)) and not test(dict(base,zeros=2))
    assert not test(overlaps=1) and not test(unsupported=1)
