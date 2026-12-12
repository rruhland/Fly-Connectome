"""Audit whether public context predicts the signed effect of a joint intervention across games."""
from pathlib import Path
import sys
import numpy as np

from . import tt676_slant_response as S
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path("artifacts/tt677_response_transfer")
PLAN = ROOT/"protocol.json"
ROLES = ("constant","timing","sensors","command")
MAJOR = [0,4,5,9]


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    S.check()
    assert not _read(S.ROOT/"summary.json")["advance"]
    files = [Path(__file__),Path(S.__file__),S.PLAN,S.ROOT/"summary.json",S.MODEL,
             S.L.T.MODEL,*sorted(S.ROOT.glob("train-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Use archived TT676 training responses. Predict the signed width change per unit of "
               "drive on each joint in each of two intervals. Evaluate only opposing pairs that both "
               "paid, holding out entire teacher games. Keep both signs of incoming rotation in one "
               "fold. Compare column means, time to passing depth -1.53 with hinges at 4, 6 and 8 "
               "controls, all public optical and body readings, and the proposed movement relative "
               "to frozen present feedback. Last arm has the TT676 supplied original drive, so gives "
               "only a diagnostic. Labels are differences of postbounce location, no outcome "
               "appears in inputs. Report pooled and individual error reductions.",
        gate="Only pursue context-sensitive credit if a nonconstant readout cuts squared error by "
             ">=25 percent on the four strongest dimensions (base and wrist rotation, first and "
             "second phase), improves in all four games, and beats the constant overall."))


def features(k,drive,gain):
    # Reconstruct TT607 public packet. No future encoder or measured command is needed.
    x = k[:6]*S.A.SCALE+S.A.CENTER
    q,lag,increment = k[6:11]*.28,k[11:16]*.12,k[16:]*.046
    state = np.r_[q,increment,lag]
    t = S.Q.C.H.remaining(x)
    timing = np.r_[t,np.maximum(t-np.array([4.,6.,8.]),0.)]
    sensors = np.r_[timing,k]
    error = drive[:6]-gain@state
    settle = np.column_stack([a.reshape(2,3,5).mean(1) for a in
                              (np.clip(error,-.8,.8),np.maximum(.8-abs(error),0.))]).ravel()
    return dict(constant=np.empty(0),timing=timing,sensors=sensors,command=np.r_[sensors,settle])


def rows():
    S.check()
    with np.load(S.L.T.MODEL) as z:
        keys,drives,gain = z["x"],z["values"][:,2],z["gain"]
    for f in sorted(S.ROOT.glob("train-*.json.gz")):
        for r in _read(f)["rows"]:
            i = r["i"]
            for sign,scores in zip((-1,1),r["scores"],strict=True):
                k = keys[i].copy()
                x = S.Q.rotate(k[:6]*S.A.SCALE+S.A.CENTER,sign*S.Q.SPEED,True)
                k[:6] = S.L.key(x)
                positive,negative = np.array(scores[1:11]),np.array(scores[11:])
                valid = (positive[:,1]*negative[:,1]).astype(bool)
                y = (positive[:,3]-negative[:,3])/(2*S.STEP)
                yield r["g"],features(k,drives[i],gain),np.where(valid,y,np.nan)


def fit(x,y,train,test):
    u,v = x[train],x[test]
    center = u.mean(0)
    scale = np.maximum(u.std(0),1.e-5)
    a,b = (u-center)/scale,(v-center)/scale
    bias = np.mean(y[train])
    w = np.linalg.solve(a.T@a+.35*len(a)*np.eye(a.shape[1]),a.T@(y[train]-bias))
    return b@w+bias


def assess(x,y,group):
    out = np.full_like(y,np.nan)
    for g in np.unique(group):
        for i in range(y.shape[1]):
            valid = np.isfinite(y[:,i])
            test = (group==g)&valid
            out[test,i] = fit(x,y[:,i],(group!=g)&valid,test)
    assert np.array_equal(np.isnan(out),np.isnan(y))
    return (out-y)**2


def report():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    group,z,y = zip(*rows())
    group,y = np.array(group),np.stack(y)
    scores = {}
    for role in ROLES:
        x = np.stack([v[role] for v in z])
        err = assess(x,y,group)
        if role=="constant":
            ref = err
        def gain(mask,major=True):
            a,b = err[mask],ref[mask]
            if major:
                a,b = a[:,MAJOR],b[:,MAJOR]
            return float(1-np.nansum(a)/np.nansum(b))
        allrows = np.ones(len(group),bool)
        scores[role] = dict(major=gain(allrows),all=gain(allrows,False),
            games={str(g):gain(group==g) for g in np.unique(group)},
            columns=(1-np.nansum(err,0)/np.nansum(ref,0)).tolist())
    advance = [k for k,v in scores.items() if v["major"]>=.25 and v["all"]>0 and min(v["games"].values())>0]
    result = dict(scores=scores,advance=advance,pairs=np.isfinite(y).sum(0).tolist())
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN)))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else report()
