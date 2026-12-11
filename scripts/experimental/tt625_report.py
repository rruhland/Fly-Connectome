"""Hold the exact TT624 scoring experiment fixed while changing body representation."""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt625_body_embedding as T
from .tt4_transfer_trial import _read, _write, _hash


def report():
    T.check()
    X = T.X
    start = process_time()
    p = X.check()
    with np.load(X.L.BANK) as data,np.load(T.MODEL) as model:
        bank = X.L.Library(data)
        mapper = T.board.BodyMap(T.motion.BODY)
        weights = dict(model)
    features,labels,cost,parents,rows = [],[],[],[],[]
    for i,c in enumerate(p["cases"]):
        z = _read(X.ROOT/f"train-{i:02}.json")
        inputs = [np.array(z[k]) for k in ("x","q","ref","prev")]
        features.append(T.features(bank,z["ids"],*inputs,weights,mapper))
        labels.append(z["legal"])
        cost.append(z["loss"])
        parents.append(c["parent_id"])
        rows.append(dict(i=i,parent=c["parent_id"]))
    original = _read(X.ROOT/"summary.json")
    y = np.array(labels,bool)
    reward = T.audit.reward(y,np.array(cost))
    stats = {}
    for role in ("value","shuffled"):
        pred,folds = T.audit.predictions(np.array(features),reward,parents,role=="shuffled")
        select = pred.argmax(1)
        good = y[np.arange(len(y)),select]
        ranks = []
        for i,r in enumerate(rows):
            assert original["rows"][i]["fold"]==folds[i]
            order = T.audit.order(y[i],pred[i])
            if order is not None:
                ranks.append(order)
            r[role] = dict(order=order,choice=int(select[i]),paid=bool(good[i]),fold=int(folds[i]),values=pred[i].tolist())
        stats[role] = dict(legal=int(good.sum()),order=float(np.mean(ranks)),mixed=len(ranks),
                           saves=int(sum(good & ~y[:,0])),lost=int(sum(y[:,0] & ~good)))
    v = stats["value"]
    passed = v["legal"]>=max(40,stats["shuffled"]["legal"]+4) and v["order"]>=max(.65,original["value"]["order"]+.05)
    print(stats,passed)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),weights=_hash(T.MODEL),
                                      rows=rows,stats=stats,passed=passed,cpu=process_time()-start))


if __name__=="__main__":
    report()
