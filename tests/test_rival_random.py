"""CL1986. Public chronologies, exact comparisons, launches and native controls."""
import gzip
from pathlib import Path
import json
import sys
import numpy as np
import pytest


@pytest.fixture(scope="module")
def job():
    sys.setrecursionlimit(max(7400,sys.getrecursionlimit()))
    from scripts.continual import rival_random_score as sc
    return sc


def test_no_shared_launches_or_perturbation_reserve(job):
    data=json.loads(job.job.DECK.read_bytes())
    deck=data["deck"]
    assert data["seed"]==32198600 and len(deck["assessment"])==24
    assert len(set(deck["fingerprints"].values()))==len(deck["fingerprints"])==40
    ids={str(r["id"]) for r in deck["assessment"]}|set(map(str,deck["continuation_ids"]))
    assert set(deck["fingerprints"])==ids
    assert not any(91000000<=int(k)<=91099999 for k in ids)
    for path in data["pins"]:
        if path.endswith("/allocation.json"):
            prev=json.loads(Path(path).read_bytes())["deck"]["fingerprints"]
            assert ids.isdisjoint(prev) and set(deck["fingerprints"].values()).isdisjoint(prev.values())
    assert all(job.earlier.digest(k)==h for k,h in json.loads(job.job.LOCK.read_bytes()).items())


def test_no_frozen_evidence_leaks(job):
    roles=json.loads(job.OUT.read_bytes())["data"]
    assert not any(roles["frozen"]["histories"])
    assert not any(t["gain"] or t["changed"] for t in roles["frozen"]["optical"])
    for role in ("original","high"):
        traces=roles[role]["optical"]
        assert traces[0]["gain"]==0. and any(t["changed"]for t in traces)
        assert min(np.diff(roles[role]["histories"]))>0
        assert roles[role]["histories"][-1]==len(traces)


def test_complete_replay_scores_unchanged(job):
    summary=json.loads(job.OUT.read_bytes())
    for k,v in summary["data"].items():
        proof=json.loads((job.ROOT/f"{k}.json").read_bytes())
        assert v["scores"]==[r["score"] for r in proof["rows"]]
        assert v["shots"]==v["total"]+24 and v["complete"]==24
        assert v["zeros"]==0 and v["replies"]==1 and not v["reached_target"]
        assert v["at_least_30"]==0 and np.median(v["scores"])==v["median"]
        p=job.ROOT/f"cuts-{k}.npz"
        with np.load(p,allow_pickle=False) as cuts:
            assert len(cuts["index"])==3*v["total"]+24
            assert len(set(map(tuple,cuts["index"])))==len(cuts["q"])
        assert summary["costs"][k]["unsupported"]==0
    for k,n in (("original",139),("high",149),("frozen",107)):
        assert summary["data"][k]["total"]==n
    f=summary["pair"]["frozen"]
    assert (f["longer"],f["shorter"],f["trim"],f["saved"],f["lost"])==(7,1,28,4,0)
    assert f["timing"]==0 and f["optical"]==13


def test_replacement_serve_timing_and_indices(job):
    # Identical ordinal is legal on a re-serve. Global observations are contiguous.
    g=dict(points=[dict(point_index=i,obs=[None]*52,offers=2) for i in range(2)],
           trials=[dict(t=j+18) for j in (0,52)],
           requests=[r for j in (0,52) for r in (dict(tick=j+3,recovery=j+10),dict(tick=j+25))])
    windows=list(job.proof.windows(g))
    assert [(r[1],r[2],r[-1]) for r in windows]==[
            (0,0,[3]),(0,1,[14,18,25]),(1,0,[55]),(1,1,[66,70,77])]
    g["points"][1]["offers"]=1
    with pytest.raises(AssertionError):
        list(job.proof.windows(g))


def test_counterfactual_requires_matching_observations(job):
    with gzip.open(job.job.path("high",0)) as f:
        high=json.load(f)["game"]
    with gzip.open(job.job.path("frozen",0)) as f:
        fixed=json.load(f)["game"]
    assert job.score.first(high,high) is None
    v=job.score.first(high,fixed)
    assert not v["early"] and v["paired"]
    fixed["points"][0]["obs"][v["t"]][2][0]+=.01
    with pytest.raises(AssertionError):
        job.score.first(high,fixed)


def test_no_unknown_player_or_archive(job):
    with pytest.raises(ValueError):
        job.job.player("unrecognized",[])
    with pytest.raises(ValueError):
        job.proof.inputs("unrecognized")
