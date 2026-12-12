"""Where on the paddle do the recoveries and losses occur? Can the pupil tell beforehand?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

from . import tt698_motor_resolution as R, tt697_anticipated_contact as C
from .tt4_transfer_trial import _read,_write,_hash

T,D,F = C.T,C.D,C.F
ROOT = Path("artifacts/tt699_grazing")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    R.check()
    C.check()
    paths = [Path(__file__),Path(C.__file__),Path(R.__file__),R.PLAN,C.PLAN,
             R.ROOT/"summary.json",C.ROOT/"summary.json"]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Reissue TT698 unmodified, halfway and full changes. Grade the unmodified direct "
        "TT655 movement separately on TT571. Inspect nominal paddle contact radius or absent hit "
        "at each grade, including halfway losses and repairs. Independently forecast impact offset "
        "using the TT697 learned motor projection of one drive from the corresponding public "
        "observations. No decisions or actual actions use nominal measurements. Report ranking "
        "and fixed thresholds on each historical panel separately. TT553 real outcomes describe "
        "the earlier controller, not the same movement.",
        gate="Treat wide contact or missing the blade as a major remedy only if no hit or actual "
        "radius >=60mm explains at least half the modeled direct faults on EACH roster with at "
        "most one fifth of successes included. Use projected offset as a possible trigger only "
        "if AUC >=.75 and the fixed 60mm warning catches >=40 percent of faults with <=20 percent "
        "successes flagged on each roster. Otherwise do not pursue this trigger."))


def counts(flag,ok):
    return dict(flagged=int(sum(flag)),faults=int(sum(flag&~ok)),successes=int(sum(flag&ok)),
                recall=float(flag[~ok].mean()),false_alarm=float(flag[ok].mean()))


def describe(y,fb,estimate,stock):
    ok = y[:,1].astype(bool)
    hit = fb[:,1]>.5
    radius = fb[:,8]
    wide = ~hit|(radius>=.06)
    return dict(legal=int(sum(ok)),faults=int(sum(~ok)),no_hit=int(sum(~hit)),actual=counts(wide,ok),
        predicted=counts(estimate>=.06,ok),auc=float(roc_auc_score(~ok,estimate)),
        stock_auc=float(roc_auc_score(~stock,estimate)),
        mae_mm=float(1000.*np.mean(abs(estimate[hit]-radius[hit]))),
        near_median_mm=float(1000.*np.median(radius[hit&ok])),
        fault_median_mm=float(1000.*np.median(radius[hit&~ok])) if (hit&~ok).any() else None)


def assess(g,mode,actor,model,limits):
    samples = list(D.prior.records(mode))
    practice = mode=="practice"
    if practice:
        changes = np.stack([R.drives(v)[[0,2,5]] for v in R.P.collect()[0]])
        grades = np.array(_read(R.ROOT/"summary.json")["grades"])[:,[0,2,5]]
    else:
        grades = np.array(_read(C.ROOT/"summary.json")["grades"])[:,:1]
    k,s,x,d = [np.stack(t) for t in zip(*[C.packet(v,actor)[:4] for v in samples])]
    if practice:
        np.testing.assert_allclose(d,changes[:,0],atol=1.e-10,rtol=0.)
    else:
        changes = d[:,None,:]
    estimate = C.features(k,s,x,d,actor,limits,dict(motor=model))["motor"][:,4]
    out = []
    for i,r in enumerate(samples):
        h = r["history"]
        _,q,ref = D.packet(r)
        D.T.fast.load_state(g,h,24)
        loss,ok,_,fb = F.F.score(g,changes[i].reshape(-1,10,5),actor.gain,q,np.array(h[23]["q"]),ref,limits[0])
        np.testing.assert_allclose(loss,grades[i,:,0],rtol=0.,atol=1.e-8)
        np.testing.assert_array_equal(ok,grades[i,:,1])
        out.append(fb)
    fb = np.stack(out)
    result = describe(grades[:,0],fb[:,0],estimate,np.array([bool(v["case"]["paid"]) for v in samples]))
    if practice:
        ok = grades[:,:,1].astype(bool)
        wide = (fb[:,:,1]<.5)|(fb[:,:,8]>=.06)
        result["wide_by_change"] = {k:[int(sum(z)) for z in wide[mask].T] for k,mask in
            dict(half_lost=ok[:,0]&~ok[:,1],repaired=~ok[:,0]&ok[:,2],unresolved=~ok[:,0]&~ok[:,2],
                 legal_both=ok[:,0]&ok[:,2],new_high=(grades[:,0,2]<1.)&(grades[:,2,2]>=1.)).items()}
    return result,dict(estimate=estimate.tolist(),feedback=fb.tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    R.check()
    C.check()
    actor = T.Policy()
    with np.load(C.S.MODEL) as z:
        model = z["a"],z["b"],z["readout"]
    F.F.compiled()
    results,data = {},{}
    with D.E.grade_environment() as g:
        start = process_time()
        for mode in ("practice","transfer"):
            results[mode],data[mode] = assess(g,mode,actor,model,D.prior.limits())
        cpu = process_time()-start
    actual = all(z["actual"]["recall"]>=.5 and z["actual"]["false_alarm"]<=.2 for z in results.values())
    trigger = all(z["auc"]>=.75 and z["predicted"]["recall"]>=.4 and z["predicted"]["false_alarm"]<=.2
                  for z in results.values())
    print(results,actual,trigger,cpu)
    _write(ROOT/"summary.json",dict(results=results,actual=actual,trigger=trigger,cpu=cpu,
                                    protocol=_hash(PLAN),data=data))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
