import json
import numpy as np

from scripts.continual import rival_endpoint_transfer as audit, rival_endpoint_native as study


def test_practice():
    data=study.history.read(study.PILOT)
    assert len(data["rows"])==32 and len(data["options"])==36
    count=np.array([[v["win"] for v in r["answers"]] for r in data["rows"]])
    i=data["options"].index(list(audit.OPTION))
    assert np.flatnonzero(count[:,:,0].sum(0)>29).tolist()==[i]
    assert count[:,i].all(1).sum()==29
    assert all(study.history.digest(p)==h for p,h in data["pins"].items())


def test_saved_courts():
    s=json.loads((study.ROOT/"cuts-0.json").read_bytes())
    assert all(study.history.digest(p)==h for p,h in s["pins"].items())
    with np.load(study.ROOT/"cuts-0.npz") as data:
        assert len(data["index"])==270
        assert (data["index"][:,1]<0).sum()==123
        assert (data["index"][:,1]>0).sum()==123


def test_inference_and_reissue():
    reader=study.model(set())
    t=study.history.read(audit.OUT)
    assert all(study.history.digest(p)==h for p,h in t["pins"].items())
    limits=np.array(study.history.read(study.old.OUT)["limits"])
    for key,n,total,stable in (("earlier",21,19,19),("recent",29,20,18)):
        seq=t[key]["rows"]
        assert len(seq)==n
        v=np.array([[x["win"] for x in r["physical"][1]["grades"]] for r in seq])
        assert v[:,0].sum()==total and v.all(1).sum()==stable
        for r in seq:
            z=reader.issue(np.array(r["f"]),np.array(r["ref"]),limits,audit.OPTION)
            assert abs(z).max()<=.8
            np.testing.assert_array_equal(z,r["commands"][1])
