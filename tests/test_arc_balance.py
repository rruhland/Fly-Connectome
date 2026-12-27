import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import arc_balance as sensor


def test_ordinal_retains_missing_exposure():
    t = [.024,.056,.088,.152,.184,.232]
    inferred = sensor.schedule(t)
    np.testing.assert_allclose(np.diff(inferred)*30, [1,1,2,1,1],rtol=0,atol=1.e-10)
    assert np.mean(inferred)==pytest.approx(np.mean(t))


def test_censor_versus_observed_stop():
    rec = dict(segments=[None,dict(combined=.051,rise=45.,eligible=True)])
    assert sensor.credit({"regular":rec})==(1,"censored")
    rec["segments"][1]["combined"] = None
    assert sensor.credit({"regular":rec})==(0,"missing")
    with pytest.raises(ValueError):
        sensor.credit({"regular":rec},"posthoc")


def test_clock_and_visible_ablations_keep_truth():
    d = json.loads(gzip.decompress(Path("artifacts/cl1862_arc_balance/results.json.gz").read_bytes()))
    pairs = [(r["ordinary"],x) for rows in d["groups"].values() for r in rows
             for k,x in r.items() if k!="ordinary"]
    for k in sensor.METHODS:
        p = [y["n"][k]-x["n"][k] for x,y in pairs]
        y = [b["actual"]["n"]-a["actual"]["n"] for a,b in pairs]
        s = d["changes"][k]
        assert s["right"]==sum(i*j>0 for i,j in zip(p,y,strict=True))
        assert s["false"]==sum(j==0 and i!=0 for i,j in zip(p,y,strict=True))
        assert d["totals"]["all"][k]["actual"]==221
    assert d["changes"]["balance"]["right"]==18
    assert max(t["balance"]["mae"] for t in d["stress"].values())>.25


def test_balanced_speed_needs_one_source():
    data = json.loads(gzip.decompress(Path("artifacts/cl1862_arc_balance/results.json.gz").read_bytes()))
    for r in data["groups"]["original"]:
        for z in r["ordinary"]["record"]["segments"]:
            if z is not None:
                values = [z[k] for k in ("inverse","face") if z[k] is not None]
                if values:
                    assert z["combined"]==pytest.approx(np.mean(values))
                else:
                    assert z["combined"] is None
