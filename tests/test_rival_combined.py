from pathlib import Path
import json
import numpy as np

from scripts.continual import rival_combined_score as score


def test_results_match_public_histories_and_witness():
    data=json.loads(score.OUT.read_bytes())
    assert all(score.earlier.digest(Path(k))==v for k,v in data["pins"].items())
    for role,target,above,net in (("high",151,19,21),("joint",136,18,6)):
        archive=json.loads((score.ROOT/f"{role}.json").read_bytes())
        summary=data["data"][role]
        assert len(archive["rows"])==24 and summary["zeros"]==0
        record=np.array([r["score"] for r in archive["rows"]])
        assert np.array_equal(record,summary["scores"])
        assert np.median(record)==summary["median"] and record.sum()==target and (record>2).sum()==above
        assert summary["opponent_misses"]==1 and summary["fallback"]==0
        assert data["pair"][role+"_original"]["net"]==net
        assert data["cost"][role]["images"]==sum(r["images"] for r in archive["rows"])


def test_opponent_miss_and_service_rule():
    g=score.read(score.path("joint",14))["game"]
    assert [(p["opening_count"],p["closing_count"],p["reason"]) for p in g["points"]]==[
        (0,5,"opponent_miss"),(5,7,"arm_fault")]
    assert sum(t["legal"] for t in score.score.records(g))==g["returns"]==7


def test_remaining_losses():
    s=json.loads(score.OUT.read_bytes())["data"]["high"]
    waiting=[r for r in s["terminal"] if r["branch"]=="wait"]
    assert len(waiting)==22 and all(r["f"][0]*r["guess"][0]>0 for r in waiting)
    assert s["branches"]["high_rear"]["legal"]==s["branches"]["high_rear"]["n"]==21
