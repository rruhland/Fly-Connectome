"""Distill actual one-clock motor innovations instead of unbounded teacher references."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.spatial import cKDTree

from . import tt503_factored_servo as stock
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt547_signed_innovation")
PLAN = ROOT / "protocol.json"
RESULT = ROOT / "held-action-prediction.json"
MODEL = ROOT / "model.npz"
CALIBRATION = Path("artifacts/tt507_paid_phase_course/practice-1.json.gz")
FOLDS = ((0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11))
K = 60


def seal():
    if PLAN.exists():
        d = _read(PLAN)
        if any(_hash(Path(f)) != h for f, h in d["pins"].items()):
            raise ValueError("Changed preregistered teacher, phase architecture or servo rails")
        return d
    demos = [Path(f) for f in _read(stock.PLAN)["demos"]]
    if len(demos) != 12:
        raise ValueError("Expected the complete frozen high-performing teacher")
    pins = [Path(__file__), Path(stock.__file__), stock.PLAN, stock.WEIGHTS, CALIBRATION,
            stock.base.ROOT / "residual.npz", *demos]
    p = dict(schema="tt547-signed-innovation", demos=list(map(str, demos)), folds=FOLDS,
        pins={str(f): _hash(f) for f in pins},
        train="All actually issued TT476 commands on phase 0–4 during paid physically received approaches. No unissued solver candidate or extrapolated reference as own target. Existing TT503 sensory key and bounded motor stay fixed. Fit controls on same data with same support and local affine readout.",
        law="At first public phase use only fitted signed residual from the physically clipped cheap reference. At phases 1–4 add a learned stable scalar times the immediately previous issued residual to the fitted current innovation. Scalar is the ridge-stabilized slope of paired residuals in the same lease, clipped to [0,.85], fit solely on training releases. Reset outside/at a new public phase zero. No command sequence, phase-dependent target trajectory, reordering, teacher observation, hidden body, or reward in control.",
        comparators="TT503's original reference-target readout with each entire test-fold release removed; same fitting subset and phase-local k=60 readout trained on signed instantaneous residuals without memory. Also report teacher-history innovation as an audit, not a viable controller or advancement comparator.",
        testing="Four fixed folds of completely withheld teacher sessions, chronological autonomous action history (not teacher forcing), on fixed actually observed ball/body/reference streams. Mean per-release normalized command RMSE and strong opposite direction near paid impact, for first and later decision clocks. Native contact used only to select physically paid example windows and score diagnostic, never inference.",
        advance="On the late paid eight-clock slice, recurrent law must reduce mean per-release RMSE at least 3% against both controls, without increasing strong opposite direction count and with improvement over reference TT503 in at least 8/12 source releases. Otherwise no physical evaluation or phase sweep. Archive metrics are not demonstrated physical competence.")
    ROOT.mkdir(exist_ok=True)
    _write(PLAN, p)
    return p


def limit_target(target, ref, stride, lo, hi):
    return np.clip((np.clip(target, lo, hi) - ref) / stride, -.8, .8)


def limit_signed(u, ref, stride, lo, hi):
    return np.minimum(np.maximum(u, np.maximum(-.8, (lo-ref)/stride)),
                      np.minimum(.8, (hi-ref)/stride))


def data(p):
    at = process_time()
    stride, lo, hi = map(np.asarray, _read(CALIBRATION)["rows"][0]["record"]["calibration"])
    with np.load(stock.WEIGHTS) as z:
        D, phase = z["targets"].astype(float), z["ages"]
    _, key, _ = stock.base.bank()
    ref, teacher, actual, group, paid, late, counts, ids = [], [], [], [], [], [], [], []
    for i, f in enumerate(p["demos"]):
        source = _read(Path(f)); record = source["record"]
        z = record["public_demonstration"]; n = len(z)
        r = np.array([a["ref"] for a in z]); d = np.array([a["teacher_ref"] for a in z])
        u = np.array(record["actions"])
        if not (np.array_equal(u, [a["u"] for a in z]) and np.array_equal(u, limit_target(d,r,stride,lo,hi))):
            raise ValueError("Rail convention does not reproduce an actual teacher command")
        if [int(a["tick"]) for a in record["searches"]] != np.flatnonzero(phase[sum(counts):sum(counts)+n]==0).tolist():
            raise ValueError("Existing public pursuit clock has changed")
        P, L = np.zeros(n,bool), np.zeros(n,bool)
        for receipt in record["placements"]["delivered"]:
            if not receipt["near_landed"] or not receipt["near_contact"]:continue
            a = int(receipt["far_contact"]["step"])-1
            b = int(receipt["near_contact"]["step"])-1
            P[max(0,a):b+1] = True
            L[max(0,b-7):b+1] = True
        counts.append(n); ids.append(source["id"]); group.extend([i]*n)
        ref.extend(r); teacher.extend(d); actual.extend(u); paid.extend(P); late.extend(L)
    ref, teacher, actual, group, paid, late = map(np.asarray, (ref,teacher,actual,group,paid,late))
    if len(actual) != 117026 or len(key) != len(actual):
        raise ValueError("Teacher training and remembered sensory keys no longer aligned")
    cheap = teacher.copy(); cheap[:,:5] -= D
    base = limit_target(cheap,ref,stride,lo,hi)
    residual = actual[:,:5]-base[:,:5]
    history = np.zeros_like(residual)
    continuous = np.r_[False, (phase[1:]==phase[:-1]+1)&(phase[1:]>0)&(group[1:]==group[:-1])]
    history[continuous] = residual[np.flatnonzero(continuous)-1]
    available = (phase >= 0)&paid
    # Compare how often the shown desired reference is not physically distinguishable at this tick.
    opportunity = phase >= 0
    def label_condition(mask):
        q = np.flatnonzero(mask)
        raw = (teacher[q,:5]-ref[q,:5])/stride[:5]
        changed_ref = abs(D[q])>.005
        return dict(clocks=len(q),changed_ref_axes=int(changed_ref.sum()),
            desired_rate_outside_rail_axes=int((abs(raw)>.800001).sum()),
            substantive_ref_on_same_signed_command_axes=int((changed_ref&(abs(residual[q])<1e-6)).sum()))
    audit = dict(all_opportunities=label_condition(opportunity),paid_approach=label_condition(available),
        first_clock=label_condition(phase==0),late_paid=label_condition(late&opportunity),
        complete_clock_counts=counts,private_evaluator_used_in_actor=False,
        reconstructed_same_actual_sign_outside_active=bool(np.max(abs(residual[~opportunity]))<1e-7),
        cpu_s=process_time()-at)
    if not audit['reconstructed_same_actual_sign_outside_active']:
        raise ValueError("Cheap motor should produce exact signed output outside decisions")
    return dict(stride=stride[:5],lo=lo[:5],hi=hi[:5],ref=ref[:,:5],cheap=cheap[:,:5],base=base[:,:5],
        r=residual,u=actual[:,:5],history=history,continuous=continuous,phase=phase,group=group,
        key=key,D=D,train=available,late=late,ids=np.array(ids),audit=audit)


def alpha_for(d, mask):
    a = np.zeros(5)
    for age in range(1,5):
        j = mask & d["train"] & (d["phase"]==age) & d["continuous"]
        rows = d["group"][j]
        w = 1.0/np.bincount(rows,minlength=12)[rows,None]
        old, actual = d["history"][j], d["r"][j]
        a[age]=np.clip(np.sum(w*old*actual)/(np.sum(w*old*old)+.10),0.,.85)
    return a


def local(key, known, tree, targets):
    """Batched algebraic equivalent to TT487's k=60 local affine readout."""
    key=np.atleast_2d(key)
    dist, ix = tree.query(key,k=K,eps=.05)
    weights=1./np.maximum(dist,.05)**2; weights/=weights.sum(1,keepdims=True)
    off=known[ix]-key[:,None,:]
    c=np.einsum('mk,mkj->mj',weights,off)
    z=off-c[:,None,:]
    gram=np.einsum('mki,mkj,mk->mij',z,z,weights)
    nd=gram.shape[-1]
    gram[:,np.arange(nd),np.arange(nd)] += .035
    v=np.linalg.solve(gram,c[:,:,None])[:,:,0]
    w=weights*(1.-np.einsum('mkj,mj->mk',z,v))
    w[dist[:,0]<1.e-5]=np.r_[1.,np.zeros(K-1)]
    target=targets[ix]
    result=np.einsum('mk,mkj->mj',w,target)
    return np.clip(result,target.min(1),target.max(1))


def closed(d,idx,pred,a):
    durable=np.zeros(5)
    issued=np.empty((len(idx),5)); forced=np.empty_like(issued)
    prev=-99
    for n,i in enumerate(idx):
        age=d["phase"][i]
        if age==0 or i!=prev+1:durable.fill(0.)
        args=(d["ref"][i],d["stride"],d["lo"],d["hi"])
        base=d["base"][i]
        issued[n]=limit_signed(base+pred[n]+a[age]*durable,*args)
        forced[n]=limit_signed(base+pred[n]+a[age]*d["history"][i],*args)
        durable=issued[n]-base
        prev=i
    return issued,forced


def grade_one(d, test):
    train = ~np.isin(d["group"],test)
    a=alpha_for(d,train)
    eval_= np.flatnonzero(~train&(d["phase"]>=0))
    ix = {i:n for n,i in enumerate(eval_)}
    four=np.empty((4,len(ix),5))
    for age in range(5):
        old_idx = train & (d["phase"]==age)
        new_idx = old_idx & d["train"]
        keys = [d['key'][t] for t in (old_idx,new_idx)]
        trees = [cKDTree(k) for k in keys]
        dest=np.flatnonzero(d["phase"][eval_]==age)
        innovations=d["r"][new_idx]-a[age]*d["history"][new_idx]
        new_t=np.c_[d["r"][new_idx],innovations]
        for rows in np.array_split(dest, max(1,(len(dest)+255)//256)):
            v=eval_[rows]
            o=local(d['key'][v],keys[0],trees[0],d["D"][old_idx])
            z=local(d['key'][v],keys[1],trees[1],new_t)
            four[0,rows]=limit_target(d["cheap"][v]+o,d["ref"][v],d["stride"],d["lo"],d["hi"])
            four[1,rows]=limit_signed(d["base"][v]+z[:,:5],d["ref"][v],d["stride"],d["lo"],d["hi"])
            four[2,rows]=z[:,5:]
    four[2],four[3]=closed(d,eval_,four[2],a)
    records=[]
    for g in test:
        z=d["group"][eval_]==g
        mask=dict(phase0=z&(d["phase"][eval_]==0),all_active=z,late_paid=z&d["late"][eval_],
                  late_phase0=z&d["late"][eval_]&(d["phase"][eval_]==0),
                  late_follow=z&d["late"][eval_]&(d["phase"][eval_]>0))
        row=dict(index=g,id=int(d["ids"][g]),alpha=a.tolist(),outcomes={})
        for m,q in mask.items():
            u=d["u"][eval_[q]]
            vv=four[:,q]
            dt=np.diff(vv,axis=1)
            dd=np.diff(u,axis=0)
            isnext=np.diff(eval_[q])==1
            if not len(u):raise ValueError("No held approach in one diagnostic arm")
            row["outcomes"][m]=dict(clocks=len(u),strong_axes=int((abs(u)>.13).sum()),
                rms=np.sqrt(np.mean((vv-u)**2,axis=(1,2))).tolist(),
                wrong=((vv*u<-.013)&(abs(u)>.13)).sum(axis=(1,2)).tolist(),
                slew_rms=(np.sqrt(np.mean((dt[:,isnext]-dd[isnext])**2,axis=(1,2))).tolist()
                          if isnext.any() else None))
        records.append(row)
    return records


def fit():
    p=seal(); cpu, wall=process_time(),perf_counter()
    d=data(p); rows=[]
    for test in FOLDS:
        rows.extend(grade_one(d,test));print("TT547 held teacher releases", test, flush=True)
    agg={}
    for k in rows[0]["outcomes"]:
        R=[r["outcomes"][k] for r in rows]
        agg[k]=dict(rms=np.mean([r["rms"] for r in R],axis=0).tolist(),
            wrong=np.sum([r["wrong"] for r in R],axis=0).tolist(),clocks=sum(r["clocks"] for r in R),
            strong_axes=sum(r["strong_axes"] for r in R),
            slew_rms=(np.mean([r["slew_rms"] for r in R if r["slew_rms"] is not None],axis=0).tolist()
                      if any(r["slew_rms"] is not None for r in R) else None))
    p8=agg["late_paid"]
    g=dict(three_percent_vs_TT503=p8["rms"][2]<=.97*p8["rms"][0],
           three_percent_vs_stateless=p8["rms"][2]<=.97*p8["rms"][1],
           no_more_opposite_sign=p8["wrong"][2]<=min(p8["wrong"][:2]),
           eight_release_gains=sum(r["outcomes"]["late_paid"]["rms"][2]<r["outcomes"]["late_paid"]["rms"][0]
                                   for r in rows)>=8)
    mask=np.ones(len(d["group"]),bool);a=alpha_for(d,mask);save={}
    for age in range(5):
        j=d["train"] & (d["phase"]==age)
        save[f"K{age}"]=d['key'][j].astype(np.float32)
        save[f"V{age}"]=(d["r"][j]-a[age]*d["history"][j]).astype(np.float32)
    np.savez_compressed(MODEL,alpha=a,**save)
    out=dict(protocol_sha256=_hash(PLAN),model_sha256=_hash(MODEL),
             modes=["reference TT503 matched release excluded","stateless signed","issued-history innovation","teacher-history diagnostic"],
             alpha_all=a.tolist(),rows=rows,overall=agg,label_condition=d["audit"],advance=all(g.values()),gate=g,
             native_controls=0,wall_s=perf_counter()-wall,cpu_s=process_time()-cpu)
    _write(RESULT,out);print("TT547 literal paid command prediction",p8,g,flush=True)
    return out


@lru_cache(maxsize=1)
def motor_model():
    with np.load(MODEL) as z:
        bank={}
        for age in range(5):
            key=z[f"K{age}"].astype(float)
            bank[age]=(key,cKDTree(key),z[f"V{age}"].astype(float))
        return bank,z['alpha']


class Player(stock.Player):
    def __init__(self, role="phased"):
        super().__init__("phased")
        self.bank,self.alpha=motor_model()
        self.previous=np.zeros(5)
        self.age=-1

    def command(self,x,q,ref,stride,lo,hi):
        at=process_time()
        raw=self.observed.base(x,q)
        f=self.observed.key(x,q,ref,raw)
        cheap,age,_=self.prior.observe(x,q,raw)
        base=limit_target(cheap,ref,stride,lo,hi)
        u=base.copy()
        if age>=0:
            history=self.previous if age>0 and self.age==age-1 else np.zeros(5)
            key,tree,target=self.bank[age]
            innovation=local(f,key,tree,target)[0]
            u[:5]=limit_signed(base[:5]+innovation+self.alpha[age]*history,ref[:5],stride[:5],lo[:5],hi[:5])
        self.previous=u[:5]-base[:5];self.age=age
        self.calls+=1;self.cpu+=process_time()-at
        return u


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','fit'))
    q=p.parse_args()
    globals()[q.stage]()
