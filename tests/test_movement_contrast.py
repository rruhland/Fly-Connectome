"""CL1933. Paired differences, withheld decisions, support and preservation checks."""
import json
from hashlib import sha256

import numpy as np
from scripts.continual import movement_contrast_rank as rank
from scripts.continual.movement_contrast_score import PLAN, LOCK, RESULT, ROOT, SOURCE, pair, model


def test_exchange_and_common_history():
    rng = np.random.default_rng(13933)
    commands = rng.normal(size=(2,9,3))
    body = rng.normal(size=(3,8))
    face = rng.normal(size=12)
    t = 2.3+model.READS
    expected = model.difference(commands,body,face,t)
    for arr,sign in ((commands+rng.normal(size=(9,3)),1.),(commands[::-1],-1.)):
        for k,v in model.difference(arr,body,face,t).items():
            np.testing.assert_allclose(v,sign*expected[k],atol=1e-10)
    np.testing.assert_array_equal(model.windows(np.array([4,2,1,-5,-7])),[-2,-1,-7,-9])
    assert model.Observer().forecast(None,None,None,None) is None


def test_forecast_and_geometry():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    data = pair.read(RESULT)
    assert len(data["holds"])==4 and len(data["rows"])==48
    source = pair.read(SOURCE)["evidence"]
    for r in data["rows"]:
        p = r["forecast"]
        assert not (r["after"] or r["late"] or r["expired"])
        assert p["now"]<p["times"][0] and p["ticks"][-1]<9.
        v = source[r["law"]+"_rehearsal"][r["i"]]["decision"]["speeds"]
        f = p["models"]["carry"]
        np.testing.assert_allclose(f["speed"],v["other"]-v["policy"],atol=1.e-8)
        np.testing.assert_allclose(model.windows(np.subtract(*r["z"][::-1])),r["actual"])
        if r["i"]%6==0:
            for k in ("latest","misleading"):
                np.testing.assert_allclose(f["travel"],p["models"][k]["travel"],atol=1.e-10)


def test_votes_and_boundaries():
    rows = pair.read(RESULT)["rows"]
    report = rank.report(rows)
    expected = json.loads((ROOT/"summary.json").read_bytes())["all"]
    assert json.loads(json.dumps(report,default=lambda z:z.tolist()))==expected
    m = report["metrics"]
    assert m["carry"]["up"]["vote"]["pass_all"]==0
    assert m["zero"]["down"]["vote"]["total"]==report["fixed"]["rehearsal"]
    assert m["carry"]["down"]["vote"]["total"]==report["fixed"]["mixed"]
    a = rows[0]["actors"]["rehearsal"]
    assert not all(rank.ok(a,dict(a,complete=None)))
    assert rank.margin(dict(a,deadline=a["hits"][1][3]),1)==-1.
    assert rank.margin(dict(a,hits=[]),2)==-1.
