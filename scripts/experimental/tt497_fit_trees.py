"""Fit one non-backprop correction forest; update its leaf counts with real paid experience."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path("artifacts/tt497_earned_rehearsal")


def fit():
    with np.load(ROOT/"examples.npz") as data:
        x,y,w,a = (data[k] for k in ("X","Y","W","A"))
    forest = ExtraTreesRegressor(n_estimators=24,max_depth=11,min_samples_leaf=15,
                                 max_features=.85,random_state=4971204,n_jobs=1)
    forest.fit(x,y,sample_weight=w)
    parts = {key:[] for key in ("left","right","threshold","feature","errors","rehearsed")}
    roots = []
    start = 0
    for estimator in forest.estimators_:
        t = estimator.tree_
        roots.append(start)
        parts["left"].append(np.where(t.children_left<0,-1,start+t.children_left))
        parts["right"].append(np.where(t.children_right<0,-1,start+t.children_right))
        parts["feature"].append(t.feature)
        parts["threshold"].append(t.threshold)
        values = t.value[:,:,0]
        old = t.weighted_n_node_samples
        counts = np.bincount(estimator.apply(a),minlength=t.node_count)*(w.sum()/len(a))
        parts["errors"].append(values)
        parts["rehearsed"].append(values*(old/(old+counts))[:,None])
        start += t.node_count
    np.savez_compressed(ROOT/"leaves.npz",depth=11,roots=roots,**{k:np.concatenate(v) for k,v in parts.items()})


if __name__=="__main__":
    fit()
