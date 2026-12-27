import gzip
import json
import numpy as np
import pytest
from scripts.continual import material_partition as study


def read(name):
    return json.loads(gzip.decompress((study.ROOT/name).read_bytes()))


def test_missing_is_not_zero():
    rows = [dict(i=i,lesson=None if i==1 else 20+i,cue={}) for i in range(6)]
    assert study.latest(rows,0,0) is None
    assert study.latest(rows,0,2)["lesson"]==20
    assert study.latest(rows,0,5)["lesson"]==24


def test_requires_conflict():
    assert study.advantage([[1,3],[2,2]])["gap"]==0
    assert study.advantage([[1,2],[3,1]])["gap"]==1
    with pytest.raises(ValueError):
        study.advantage([[1,2]])


def test_swaps_respect_time():
    cases = read("results.json.gz")["cases"]
    assert len(cases)==36
    for r in cases:
        for k in study.FACTORS:
            a = r[k]
            assert (a["seed"]-190201)%6<r["slot"]
            assert ((a["seed"]-190201)//6==r["group"])==(k in ("both","setup"))
            assert (r["law"]==a["law"])==(k in ("both","material"))
    assert read("results.json.gz")["totals"]["n"]["affected"]==[190201]


def test_monotone_constraints():
    v = read("motion.json.gz")
    for r in v["rows"]:
        c = np.asarray(r["conditions"])
        assert c.shape==(2,4,8) and c[:,:,0].all() and not (c[:,1:]&~c[:,:-1]).any()
        assert all(r["menu"][k]["separate"]>=r["menu"][k]["shared"] for k in r["menu"])
    for limits in v["summary"].values():
        for field in ("separate","shared"):
            scores = [a[field] for a in limits.values()]
            assert sorted(scores,reverse=True)==scores and scores[-1]==60


def test_unchanged_measurement():
    source = read("results.json.gz")
    for key in ("height","correction"):
        d = study.summarize(source["cases"],key)
        assert json.loads(json.dumps(d,default=lambda x:x.tolist()))==source["stats"][key]
    assert min(source["stats"]["correction"]["gain_material"])>0
