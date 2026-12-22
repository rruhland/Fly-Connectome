"""Body 03. Public action interventions before updates, no simulator imports."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np

from .bounce_body_score import load
from .bounce_body import STRIDE
from .bounce_effect import features, Consequence

ROOT = Path("artifacts/real_bouncing/body03")
LIMITS = np.array([[STRIDE]*5,
                   [-1.91986218,-1.74532925,-1.69,-1.65806285,-2.74384730],
                   [1.91986218,1.74532925,1.69,1.65806273,2.84120631]])
PAIRS = np.array(list(combinations(range(8),2))).T


def records():
    rows = {}
    for panel in ("cl636_action_sense","cl679_paired_dynamics"):
        seq = [r for i in range(4) for r in load(Path("artifacts")/panel/f"case-{i}.json.gz")["rows"]]
        rows[panel] = {(r["id"],r["leg"]):r for r in seq}
        assert len(seq)==len(rows[panel])==70
    nominal,weak = rows.values()
    assert set(nominal)==set(weak)
    for key,r in nominal.items():
        w = weak[key]
        for i,n in enumerate(np.minimum(r["steps"],w["steps"])):
            assert n>12
            np.testing.assert_array_equal(r["u"][i][:n],w["u"][i][:n])
            np.testing.assert_array_equal(r["q"][0][0],w["q"][i][0])
            np.testing.assert_array_equal(r["q"][0][0],r["q"][i][0])
        w["ref"] = r["ref"]
    return nominal,weak


def example(row,horizon):
    q = np.array(row["q"])
    x,target = features(q[0,0],row["ref"],np.array(row["u"])[:,:horizon],LIMITS)
    return x,target,q[:,horizon]-q[:,0]


def evaluate(data, test, horizon, prior):
    models = {k:Consequence(None if k=="cold" else prior)
              for k in ("online","frozen","cold","rolled")}
    left,right = PAIRS
    loss = []
    for j,k in enumerate(test):
        x,ref,y = example(data[k],horizon)
        predictions = {name:m.predict(x) for name,m in models.items()}
        predictions.update(zero=np.zeros_like(y),target=ref)
        def error(p):
            diff = p-y
            return float(1000*np.mean(abs(diff[left]-diff[right])))
        loss.append({name:error(p) for name,p in predictions.items()})
        # Only now reveal one measured movement, identical across controls.
        i = j%8
        for name,m in models.items():
            if name!="frozen":
                outcome = np.roll(y[i],1) if name=="rolled" else y[i]
                m.learn(x[i:i+1],outcome[None])
    def average(rows):
        return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return dict(all=average(loss),early=average(loss[:5]),later=average(loss[5:]),
                wins=sum(r["online"]<r["frozen"] for r in loss),
                losses=sum(r["online"]>r["frozen"] for r in loss),per_arrival=loss)


def report():
    nominal,weak = records()
    ids = sorted({k[0] for k in nominal})
    assert len(ids)==32
    train = [k for k in nominal if k[0] in ids[::2]]
    test = [k for k in nominal if k[0] in ids[1::2]]
    result = dict(train=train,test=test,horizons={})
    for h in (2,6,12):
        prior = Consequence()
        for k in train:
            x,_,y = example(nominal[k],h)
            prior.learn(x,y)
        result["horizons"][str(h)] = {name:evaluate(data,test,h,prior.weights())
                                      for name,data in (("nominal",nominal),("weak",weak))}
    return result


if __name__=="__main__":
    result = report()
    (ROOT/"results.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(len(result["train"]),len(result["test"]))
    for h,panels in result["horizons"].items():
        for k,row in panels.items():
            print(h,k,{n:round(v,3) for n,v in row["all"].items()},row["wins"],row["losses"])
