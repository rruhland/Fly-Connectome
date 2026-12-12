"""When can public observations flag likely failures of late recovery on oblique receipts?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from . import tt681_oblique_transfer as P
from .tt4_transfer_trial import _read,_write,_hash

A,D,T = P.A,P.D,P.T
ROOT = Path("artifacts/tt682_preparation_warning")
PLAN = ROOT/"protocol.json"
AGES = (0,5,10)
HARD = (0,89,115,116)
LABELS = ("unresolved","stock","direct")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    P.check()
    z = _read(P.ROOT/"practice.json")
    assert not z["advance"] and tuple(v["i"] for v in z["rows"] if not any(a[1] for a in v["grades"]))==HARD
    paths = [Path(__file__),P.PLAN,P.ROOT/"practice.json",A.PLAN,A.ROOT/"rest.json",A.C.B.BANK,
             A.C.ROOT/"summary.json",*sorted(A.ROOT.glob("*-*.json.gz")),
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"] if g["role"]=="practice"]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Use all 217 oblique TT678 practice observations with real stock failure labels, isolated "
               "TT655 failure labels and inability to recover in TT680 teaching. Fit matched ExtraTrees "
               "classifiers separately for each label on public state at onset, +5 or +10. Check ranking "
               "on all 148 TT568 approaches without filtering on future lateral speed. Also report "
               "lateral-only retrospectively. The four TT681 common lateral failures are preidentified "
               "development targets, never training examples. No parent identifier or future reading "
               "in a feature. Top fifth by rank is retrospective capacity, not a live threshold.",
        gate="Use the unresolved predictor at the earliest age <=5 with >=3/4 common misses inside "
             "the top 30 of 148 and top 11 of 51, and >=10 true TT553 faults among those 30. "
             "Compare with learning only immediate failure. If it fails, stop before trying to "
             "assign costly early practice by predicted risk. Do not deploy a roster rank."))


def features(h,t):
    a,b = h[14+t],h[13+t]
    q = T.B.body(a["q"],b["q"],a["ref"])
    x = np.array(a["x"])
    dt = (-1.53-x[1])/x[4]
    cross = [dt,x[0]+dt*x[3],x[2]+dt*x[5]-4.905*dt*dt]
    return np.r_[x,np.abs(x[[0,3]]),q,cross,abs(cross[1]),x[0]*x[3]]


def measure(score,hard,fault,mask):
    k = int(np.ceil(mask.sum()*.2))
    ids = np.flatnonzero(mask)
    chosen = ids[np.argsort(-score[ids],kind="stable")[:k]]
    return dict(n=k,hard=int(hard[chosen].sum()),stock=int(fault[chosen].sum()),
                hard_auc=float(roc_auc_score(hard[ids],score[ids])),stock_auc=float(roc_auc_score(fault[ids],score[ids])),
                chosen=chosen.tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    rows,_ = A.collect("rest")
    bank = _read(A.C.B.BANK)["rows"]
    train = [bank[v["i"]] for v in rows]
    test = list(D.prior.records("practice"))
    groups = {r["case"][k] for r in train for k in ("parent","id")}
    assert not groups.intersection(r["case"][k] for r in test for k in ("parent","id"))
    role = _read(A.ROOT/"rest.json")["selected"]
    labels = dict(unresolved=[not A.grades(v,role)[0,1] for v in rows],
                  stock=[not v["case"]["paid"] for v in train],direct=[not A.grades(v,"base")[0,1] for v in rows])
    hard = np.isin(np.arange(len(test)),HARD)
    fault = np.array([not v["case"]["paid"] for v in test])
    lateral = np.array([abs(v["history"][24]["x"][3])>.5 for v in test])
    assert hard.sum()==4 and lateral.sum()==51 and len(test)==148
    start = process_time()
    stats = {}
    selected = None
    for age in AGES:
        x,z = [np.stack([features(v["history"],age) for v in group]) for group in (train,test)]
        phase = {}
        for label in LABELS:
            model = ExtraTreesClassifier(n_estimators=256,min_samples_leaf=4,max_features=.6,random_state=682,n_jobs=1)
            model.fit(x,labels[label])
            s = model.predict_proba(z)[:,1]
            full = measure(s,hard,fault,np.ones(len(test),bool))
            wing = measure(s,hard,fault,lateral)
            phase[label] = dict(all=full,lateral=wing,scores=s.tolist())
            print(age,label,full["hard"],wing["hard"],full["stock"],round(full["hard_auc"],3),flush=True)
            if (label=="unresolved" and age<=5 and selected is None and full["hard"]>=3
                    and wing["hard"]>=3 and full["stock"]>=10):
                selected = age
        stats[str(age)] = phase
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),selected=selected,advance=selected is not None,
           stats=stats,train={k:sum(v) for k,v in labels.items()},cpu=process_time()-start))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
