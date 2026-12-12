"""Fit a fixed causal warning threshold without access to evaluation scores."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from . import tt682_preparation_warning as H
from .tt4_transfer_trial import _read,_hash,_write

D,A = H.D,H.A
ROOT = Path("artifacts/tt683_warning_transfer")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"warning.npz"
LABELS = ("unresolved","stock","direct")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    assert _read(H.ROOT/"summary.json")["selected"]==5
    files = [Path(__file__),H.PLAN,H.ROOT/"summary.json",Path(H.__file__),A.PLAN,A.ROOT/"rest.json",
             A.C.B.BANK,*sorted(A.ROOT.glob("*-*.json.gz")),D.T.PLAN,
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Freeze the ExtraTrees cue+5 predictor of TT680 late search failure. Learn thresholds "
               "only through grouped six-fold predictions on all 620 TT678 practice arrivals. Exclude "
               "the parent throughout each fold and train on oblique receipts only, as in TT682. "
               "Use the 80th percentile of pooled training-fold scores as fixed threshold. Fit all "
               "three classifiers and thresholds identically, with unresolved as sole primary. Verify "
               "tree inference. Apply one arrival at a time on all 178 TT571 historical TT553 receives. "
               "Also show earlier development panel TT568. No later velocity, action or score in decisions.",
        gate="On TT571 require primary to capture >=9 of 24 real faults, flag <=45 of 178, with "
             "at least twice the unconditional fault rate among flagged and ROC AUC >=.70. This permits "
             "a test of ability to intervene from +5 only. Compare other labels without substitution. "
             "No policy promotion, independent fresh evaluation or qualification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit_tree(x,y):
    model = H.ExtraTreesClassifier(n_estimators=256,min_samples_leaf=4,max_features=.6,random_state=682,n_jobs=1)
    return model.fit(x,y)


def compile_trees(model):
    roots,children,feature,threshold,prob = [],[],[],[],[]
    i = 0
    for v in model.estimators_:
        t = v.tree_
        roots.append(i)
        child = np.stack([t.children_left,t.children_right],axis=1)
        idx = np.arange(t.node_count)
        children.append(np.where(child<0,idx[:,None],child)+i)
        feature.append(np.maximum(t.feature,0))
        threshold.append(t.threshold)
        y = t.value[:,0,:]
        prob.append(y[:,1]/y.sum(axis=1))
        i += t.node_count
    return dict(roots=np.array(roots),depth=np.array(max(v.tree_.max_depth for v in model.estimators_)),
                children=np.vstack(children),feature=np.concatenate(feature),threshold=np.concatenate(threshold),
                prob=np.concatenate(prob))


def predict(tree,x):
    x = np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Expected finite public observations")
    j = tree["roots"]
    for _ in range(int(tree["depth"])):
        b = x[tree["feature"][j]]>tree["threshold"][j]
        j = tree["children"][j,b.astype(np.int32)]
    return float(tree["prob"][j].mean())


def fit():
    check()
    start = process_time()
    bank = _read(A.C.B.BANK)["rows"]
    x = np.stack([H.features(r["history"],5) for r in bank])
    group = np.array([r["case"]["parent"] for r in bank])
    rows,_ = A.collect("rest")
    role = _read(A.ROOT/"rest.json")["selected"]
    ids = np.array([r["i"] for r in rows])
    actual = np.array([not r["case"]["paid"] for r in bank])
    labels = dict(unresolved=np.array([not A.grades(v,role)[0,1] for v in rows]),
                  stock=actual[ids],direct=np.array([not A.grades(v,"base")[0,1] for v in rows]))
    arrays,thresholds = {},{}
    for name,y in labels.items():
        scores = np.full(len(x),np.nan)
        for train,test in GroupKFold(n_splits=6).split(x,groups=group):
            use = np.isin(ids,train)
            assert set(group[ids[use]]).isdisjoint(group[test])
            m = fit_tree(x[ids[use]],y[use])
            scores[test] = m.predict_proba(x[test])[:,1]
        assert np.isfinite(scores).all()
        thresholds[name] = float(np.quantile(scores,.8))
        m = fit_tree(x[ids],y)
        tree = compile_trees(m)
        np.testing.assert_allclose([predict(tree,k) for k in x],m.predict_proba(x)[:,1],rtol=0,atol=1.e-12)
        arrays.update({name+"_"+k:v for k,v in tree.items()})
        arrays[name+"_oof"] = scores
    np.savez_compressed(MODEL,**arrays)
    _write(ROOT/"fit.json",dict(model=_hash(MODEL),protocol=_hash(PLAN),thresholds=thresholds,
                                cpu=process_time()-start))
    print(thresholds,flush=True)


class Warning:
    def __init__(self,label="unresolved"):
        meta = _read(ROOT/"fit.json")
        assert meta["protocol"]==_hash(PLAN) and meta["model"]==_hash(MODEL)
        self.threshold = meta["thresholds"][label]
        with np.load(MODEL) as z:
            self.tree = {k[len(label)+1:]:z[k] for k in z.files if k.startswith(label+"_") and not k.endswith("_oof")}

    def __call__(self,x,q,prev,ref):
        if x is None or x[4]>=-.85:
            return 0.
        h = [None]*13+[dict(q=prev),dict(x=x,q=q,ref=ref)]
        return predict(self.tree,H.features(h,0))


def stats(score,threshold,fault):
    n = len(fault)
    flagged = score>=threshold
    rate = float(fault[flagged].mean()) if flagged.any() else 0.
    return dict(n=n,flagged=int(flagged.sum()),total=int(fault.sum()),found=int((flagged&fault).sum()),
                rate=rate,lift=rate/float(fault.mean()),auc=float(roc_auc_score(fault,score)))


def run(mode):
    check()
    bank = _read(A.C.B.BANK)["rows"]
    groups = {r["case"][k] for r in bank for k in ("parent","id")}
    observations = list(D.prior.records(mode))
    assert not groups.intersection(r["case"][k] for r in observations for k in ("parent","id"))
    models = {k:Warning(k) for k in LABELS}
    rows = []
    start = process_time()
    for i,r in enumerate(observations):
        h = r["history"]
        v = h[19]
        score = {k:m(v["x"],v["q"],h[18]["q"],v["ref"]) for k,m in models.items()}
        rows.append(dict(i=i,parent=r["case"]["parent"],arrival=r["case"]["arrival"],scores=score,
                         fault=not r["case"]["paid"]))
    cpu = process_time()-start
    fault = np.array([r["fault"] for r in rows])
    result = {}
    for k,m in models.items():
        score = np.array([r["scores"][k] for r in rows])
        result[k] = stats(score,m.threshold,fault)
        if mode=="practice":
            ref = _read(H.ROOT/"summary.json")["stats"]["5"][k]["scores"]
            np.testing.assert_allclose(score,ref,atol=1.e-12,rtol=0)
    a = result["unresolved"]
    assert a["total"]==24 and a["n"]==(178 if mode=="transfer" else 148)
    advance = mode=="transfer" and a["found"]>=9 and a["flagged"]<=45 and a["lift"]>=2 and a["auc"]>=.70
    print(mode,result,advance,flush=True)
    _write(ROOT/f"{mode}.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),rows=rows,stats=result,
                                    advance=advance,cpu=cpu))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    else:
        run(sys.argv[1])
