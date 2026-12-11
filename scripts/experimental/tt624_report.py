"""Cross-fit public movement values, grouping all candidates and offers by original release."""
from pathlib import Path
from itertools import product
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import tt624_demonstration_value as T
from .tt4_transfer_trial import _read, _write, _hash


def reward(legal,loss):
    return .8*legal+.2*np.clip((10.-loss)/15.,0.,1.)


def predictions(x,y,parents,shuffle):
    rng = np.random.default_rng(T.SEED)
    groups = rng.permutation(sorted(set(parents)))
    target = np.asarray([rng.permutation(row) for row in y]) if shuffle else y
    result = np.full(y.shape,np.nan)
    folds = np.full(len(parents),-1)
    for i,held in enumerate(np.array_split(groups,5)):
        test = np.isin(parents,held)
        folds[test] = i
        tree = ExtraTreesRegressor(n_estimators=160,min_samples_leaf=5,max_features="sqrt",
                                   random_state=T.SEED+i,n_jobs=1)
        tree.fit(x[~test].reshape(-1,x.shape[-1]),target[~test].ravel())
        result[test] = tree.predict(x[test].reshape(-1,x.shape[-1])).reshape(-1,x.shape[1])
    assert np.isfinite(result).all() and (folds>=0).all()
    return result,folds


def order(y,v):
    if y.all() or not y.any():
        return None
    return float(np.mean([1. if a>b else 0. if a<b else .5 for a,b in product(v[y],v[~y])]))


def report():
    p = T.check()
    with np.load(T.L.BANK) as data:
        bank = T.L.Library(data)
    states,losses,outcomes,parents,rows = [],[],[],[],[]
    for i,c in enumerate(p["cases"]):
        f = T.ROOT/f"train-{i:02}.json"
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["i"]==i
        inputs = [np.array(z[k]) for k in ("x","q","ref","prev")]
        assert z["ids"]==T.neighbors(bank,*inputs[:3])
        states.append(T.features(bank,z["ids"],*inputs))
        losses.append(z["loss"])
        outcomes.append(z["legal"])
        parents.append(c["parent_id"])
        rows.append(dict(i=i,parent=c["parent_id"],source=_hash(f),cpu=z["cpu"],batch=z["batch_s"]))
    legal = np.array(outcomes,dtype=bool)
    x,y = np.stack(states),reward(legal,np.array(losses))
    result = dict(n=len(rows),parents=len(set(parents)),trials=int(y.size),paid=int(legal.sum()),
                  mean=int(legal[:,0].sum()),oracle=int(legal.any(1).sum()),
                  cpu=sum(d["cpu"] for d in rows),batch=sum(d["batch"] for d in rows))
    for role in ("value","shuffled"):
        v,folds = predictions(x,y,parents,role=="shuffled")
        chosen = v.argmax(1)
        good = legal[np.arange(len(rows)),chosen]
        values = []
        for i,d in enumerate(rows):
            r = order(legal[i],v[i])
            if r is not None:
                values.append(r)
            d.update(fold=int(folds[i]))
            d[role] = dict(choice=int(chosen[i]),scores=v[i].tolist(),paid=bool(good[i]),order=r)
        result[role] = dict(legal=int(good.sum()),saved=int((good & ~legal[:,0]).sum()),
                            lost=int((~good & legal[:,0]).sum()),order=float(np.mean(values)),mixed=len(values))
    v = result["value"]
    result["passed"] = (v["legal"]>=result["mean"]+5 and v["legal"]>=result["shuffled"]["legal"]+4
                        and v["order"]>=.60)
    print(result)
    _write(T.ROOT/"summary.json",dict(result,rows=rows,audit=_hash(Path(__file__)),protocol=_hash(T.PLAN)))


if __name__=="__main__":
    report()
