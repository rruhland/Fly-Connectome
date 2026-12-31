import json
import numpy as np
import pytest

from scripts.continual import rival_games_recover as guarded, rival_games_score as score
from scripts.continual import rival_games_native as run


@pytest.fixture(scope="module")
def result():
    return json.loads(score.OUT.read_bytes())


def test_refusal_is_scoped(result):
    x=result["absent"][0][1]
    before=guarded.credit_cue.eligible
    assert before("credit",x,True)
    with guarded.supported() as missing:
        assert not guarded.credit_cue.eligible("credit",x,True)
        assert not guarded.credit_cue.eligible("credit",None,True)
        assert missing==[["cue",x]]
    assert guarded.credit_cue.eligible is before


def test_all_games(result):
    assert all(run.digest(k)==v for k,v in result["pins"].items())
    archive=json.loads(score.repeat.OUT.read_bytes())
    assert all(run.digest(k)==v for k,v in archive["pins"].items())
    for i,stored in enumerate(archive["rows"]):
        record=run.read(run.ROOT/f"early-{i}.json.gz")
        g=record["game"]
        score.repeat.check.check_points(g,stored["points"])
        assert result["data"]["early"]["scores"][i]==g["returns"]==stored["score"]
        assert record["after"]["n"]==g["history"]
        assert len(g["samples"])==stored["images"]
        assert all(t%2==0 for t,_ in g["samples"])
        assert len(list(score.records(g)))==g["returns"]+1
    assert result["capture"]==260
    assert result["data"]["early"]["median"]==4.5 and result["data"]["original"]["median"]==5.
    assert result["data"]["early"]["above_two"]==18 and result["pair"]["net"]==-7


def test_no_future_lens_or_inference(result):
    d=run.read(run.ROOT/"early-0.json.gz")
    obs=[v for p in d["game"]["points"] for v in p["obs"]]
    m=run.motion
    model=m.forecast(m.cameras.read(909))
    images=dict(d["game"]["samples"])
    for case in d["game"]["trials"]:
        t=case["t"]
        raw=[o[1] for o in obs[t-4:t+1]]
        px=[images.get(k) for k in range(t-4,t+1)]
        px[-2:]=[[1.e9]*7]*2
        f=m.early(model,raw,px)
        np.testing.assert_allclose(f,case["guess"],rtol=0.,atol=1.e-10)
        assert m.choice(f)==case["side"]


def test_streaming_model():
    from scripts.continual import intercept_games as study
    import sys
    sys.setrecursionlimit(max(7000,sys.getrecursionlimit()))
    _,old,_=run.earlier.roster()
    models=run.models(set())
    with study.context(),guarded.supported() as missed:
        player=run.earlier.player("original",old)
        for i in range(24):
            data=run.read(run.ROOT/f"early-{i}.json.gz")
            assert data["before"]==run.earlier.state(player,"original")
            case=run.controller.Controller(player,models)
            case.begin((-1,1)[i%2])
            run.issue(case,data["game"])
            assert data["after"]==run.earlier.state(player,"original")
    assert len(missed)==1
