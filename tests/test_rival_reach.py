from pathlib import Path
import numpy as np
import pytest

from scripts.continual import rival_reach_score as score, rival_reach_transfer as trial


@pytest.fixture(scope="module")
def rows():
    return trial.history.read(trial.OUT)["rows"]


def test_decision():
    assert trial.history.digest(trial.TRANSFER)==trial.SHA
    assert trial.choice(None)==0
    assert trial.choice([np.nan,.92,.42])==0
    assert trial.choice([.075,.84,.3])==0
    assert trial.choice([.17,1.10,.42])==0
    assert trial.choice([-.17,.98,.55])==0
    assert trial.choice([-.17,.98,.46])==-1
    assert trial.choice([.30,.85,.4])==1


def test_prefix_ignores_unavailable_views(rows):
    predictor = trial.forecast(trial.cameras.read(909))
    data = trial.cameras.read(914)
    for x in rows:
        z = data["games"][x["i"]]["rows"][x["j"]-1]
        b,l = z["ball"][:5],z["blade"][:5]
        l[3:] = [None,[999.]*7]
        pred = trial.early(predictor,b,l)
        np.testing.assert_allclose(pred,x["pred"]["rgb"],atol=1.e-10,rtol=0.)
        assert trial.choice(pred)==x["signs"]["rgb"]
    with pytest.raises(ValueError):
        trial.early(predictor,b,l+[None])


def test_no_lookahead_during_preparation(rows):
    obs = trial.cameras.read(914)
    ref = trial.pose()
    limits = np.array(trial.history.read(trial.OUT)["limits"])
    for x in rows:
        if not x["signs"]["rgb"]:
            continue
        z = obs["games"][x["i"]]["rows"][x["j"]-1]
        credit = z["credit"]-z["start"]
        sign = x["signs"]["rgb"]
        r = score.trial(x,"rgb")
        for k in (1,credit-4,credit-3,len(z["ball"])-4):
            u,*_ = trial.motor.turn(np.array(x["initial"]),ref,z["ball"][credit:k+4],
                                    limits,min(k,credit-4),sign)
            np.testing.assert_array_equal(u,r["prefix"][4:k+4])
        assert np.max(abs(np.array(r["tape"])))<=.8


def test_native_controls(rows):
    assert len(rows)==113
    assert len({(r["uid"],r["j"]) for r in rows})==113
    data = score.assess()
    result = trial.history.read(trial.ROOT/"results.json.gz")
    np.testing.assert_array_equal(data.pop("cpu")[:-1],result.pop("cpu")[:-1])
    assert result==data and data["pilot"]
    assert data["practice"]["chosen"]["nominal"]["total"]==141
    assert data["transfer"]["rgb"]["failures"]==0
    assert data["transfer"]["rgb"]["actual"]["nominal"]==dict(n=113,total=98,gained=12,lost=3)
    assert data["transfer"]["rgb"]["actual"]["stable"]["total"]==90
    assert data["transfer"]["ball"]["actual"]["stable"]["total"]==84
    assert data["transfer"]["rgb"]["no_wider"]["nominal"]["total"]==79
    assert all(Path(k).is_file() for k in data["pins"])
