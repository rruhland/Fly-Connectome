"""Leave whole releases/studies out when learning from factual contrasts."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from math import sqrt
from pathlib import Path

import numpy as np

from . import tt517_contrast_corpus as archive, tt475_impact_policy as optics
from .tt4_transfer_trial import _hash,_read,_write

ROOT=archive.ROOT
PLAN=ROOT/"evaluation-protocol.json"
MODELS=("stock","pitch","lift","physical","action","learned","reduced")
ALPHA=.25


def seal():
    p=dict(schema="tt517_cross_study_transfer_v1",corpus_sha256=_hash(archive.OUT),
           script_sha256=_hash(Path(__file__)),public_calibration_sha256=_hash(optics.actuator.board.MAP),
           constraints="Fit signed pair differences with fixed .25 ridge and equal release weighting. "
                       "No ID, study, stage, achieved pose, true impact, spin, future command or referee outcome "
                       "is an input. The active actuator command is known at the common first divergent clock. "
                       "Longer action programs may differ; the comparison is not a one-tick causal impulse.",
           split="Leave all rows of the raw release, exact launch fingerprint or physical receipt out, "
                 "including linked copies in other studies. In leave-study-out also exclude all other rows "
                 "with any release/fingerprint overlap with that test study. Held 508 is a strict "
                 "external supported reduced-input test, stratified by the original roll-in.",
           thresholds="Primary comparisons have >=.025 normalized phase-aligned current action delta. "
                      "Offline advance only if >=8 TT503-roll-in baseline-vs-alternative comparisons "
                      "disagree in legality, with >=2 net newly paid distinct receipts over no-change, "
                      "no more than one loss, and no deficit in either pooled leave-study-out baseline grade "
                      "or simple signed ranking. No threshold or hyperparameter sweep.",
           deployment="The gate only licenses a later independent real test, not victory from archived arithmetic. "
                      "Do not quote in-sample candidates or use any old held launch for training validity.")
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError("Changed predeclared discriminator")
    _write(PLAN,p)
    return p


def unit(a):
    return a/max(float(np.linalg.norm(a)),1e-9)


@lru_cache(maxsize=1)
def mapper():
    return optics.body()[0]


def physical_terms(x,q,previous,ref,u):
    """Cheap fixed optical calibration and approximate contact direction features."""
    now,was,desired=mapper().predict(np.asarray([q,previous,np.r_[q[:5]+.055*u,q[5:]]]))
    n=unit(now[3:]*(1 if now[4]>=0 else -1))
    n1=unit(desired[3:]*(1 if desired[4]>=0 else -1))
    facemotion=(now[:3]-was[:3])*60+(desired[:3]-now[:3])/.060
    v=x[3:]
    approach=(facemotion-v)@n1
    departure=v+1.65*max(approach,0)*n1
    gap=x[:3]-now[:3]
    age=np.clip(-gap[1]/min(-.3,v[1]),0,.34)
    crossing=x[:3]+age*v+[0,0,-4.905*age**2]
    patch=(crossing-desired[:3])[[0,2]]
    blade_change=np.r_[(desired[:3]-now[:3])/.05,(n1-n)/.22]
    physical_score=(.12*min(departure[1],4.5)
                    -.25*abs(departure[2]-2.35)-.09*abs(departure[0])-1.5*np.linalg.norm(patch))
    return blade_change, np.r_[departure/4.,patch/.15], physical_score, blade_change[2]


def reduced_features(ctx,u):
    return np.r_[u, u[:,None].dot(ctx[None,:]).ravel()]


def optimizer_features(row):
    a,b=[np.asarray(s["current_signed"],float)[:5] for s in row["sides"]]
    out=dict(pitch=float(b[4]-a[4]),action=b-a,stock=
             float(row["stock_second"])-float(row["stock_first"]))
    p=row["public"]
    if p is None:
        ctx=np.clip(np.asarray(row["partial_public"][:6]),-6,6)
        out["reduced"]=reduced_features(ctx,b)-reduced_features(ctx,a)
        return out
    x,q,ref,previous=[np.asarray(p[k],float) for k in ("x","q","ref","q_last")]
    ctx=np.clip(np.r_[x[[0,2,3,4,5]]/[.22,.17,1.2,1.5,1.6],np.linalg.norm(ref[:5]-q[:5])/.18],-6,6)
    out["reduced"]=reduced_features(ctx,b)-reduced_features(ctx,a)
    n0,n1=[physical_terms(x,q,previous,ref,u) for u in (a,b)]
    effect=n1[0]-n0[0]
    df=n1[1]-n0[1]
    state=np.clip(np.r_[x[:3]/[.23,1.25,.9],x[3:]/[1.2,4.,1.9],
                       (q-previous)[:5]/.04,(ref-q)[:5]/.18],-3,3)
    out.update(physical=float(n1[2]-n0[2]),lift=float(n1[3]-n0[3]),
               learned=np.r_[b-a,effect,df,(b-a)[:,None].dot(state[None,:]).ravel(),
                             effect[:,None].dot(np.r_[state[:6],state[-1]][None,:]).ravel()])
    return out


def usable(row):
    if row["current_delta"]<archive.MIN_CURRENT:
        return False
    if row["public"]:
        return row["public"]["x"][4]<-.65
    return "partial_public" in row


def targets(row):
    l,r=[s["labels"] for s in row["sides"]]
    v=None
    if all(z["native_departure_v"] is not None for z in (l,r)):
        v=np.array(r["native_departure_v"])-np.array(l["native_departure_v"])
    return int(r["paid"])-int(l["paid"]),v


def collision(a,b):
    return (a["release"]==b["release"] or a["receipt"]==b["receipt"]
            or a["shot_fingerprint"]==b["shot_fingerprint"])


def ridge(rows,feature,goal):
    # Train on decisive legal pairs or the genuine continuous departure, never
    # impute an exit vector for touched/no-separation events.
    ix=0 if goal=="legal" else 1
    obs=[r for r in rows if feature in r["features"] and
         (r["y"][ix]!=0 if ix==0 else r["y"][ix] is not None)]
    if not obs:
        return None
    X=np.asarray([r["features"][feature] for r in obs]);Y=np.asarray([r["y"][ix] for r in obs])
    weights=Counter(r["release"] for r in obs)
    w=np.asarray([1./weights[r["release"]] for r in obs]);w/=w.sum()
    scale=np.sqrt(w@X**2)+.06
    X=X/scale
    B=np.linalg.solve(X.T@(w[:,None]*X)+ALPHA*np.eye(X.shape[1]), X.T@(w[:,None]*Y if ix else w*Y))
    return scale,B


def predict(r,model,key):
    if model is None or key not in r["features"]:
        return None
    scale,beta=model
    return np.asarray(r["features"][key])/scale@beta


def metrics(items,key):
    z=[(r,r["predictions"].get(key)) for r in items if r["y"][0] and r["predictions"].get(key) is not None]
    credit=lambda r,f: float(np.sign(f)==r["y"][0]) if f else .5
    scored=sum(credit(r,f) for r,f in z)
    pairs=[(r,f) for r,f in z if r["stock_first"] != r["stock_second"]]
    flips={"rescued":set(),"lost":set()}
    rescued=lost=0
    for r,f in pairs:
        if f and np.sign(f)!=np.sign(r["features"]["stock"]):
            if np.sign(f)==r["y"][0]:
                rescued+=1;flips["rescued"].add(r["receipt"])
            else:
                lost+=1;flips["lost"].add(r["receipt"])
    totals=Counter(r["receipt"] for r,_ in z)
    by_receipt=sum(credit(r,f)/totals[r["receipt"]] for r,f in z)
    return dict(discordant_pairs=len(z),discordant_receipts=len(totals),correct=scored,
                pair_accuracy=scored/len(z) if z else None,
                receipt_balanced_accuracy=by_receipt/len(totals) if totals else None,
                baseline_comparisons=len(pairs),rescued=rescued,lost=lost,
                rescue_receipts=len(flips["rescued"]),loss_receipts=len(flips["lost"]),
                positive_keys=sorted(flips["rescued"]),negative_keys=sorted(flips["lost"]))


def continuous(items):
    report={}
    for key in ("action","learned","reduced"):
        z=[(r["y"][1],r["outgoing"][key]) for r in items if r["y"][1] is not None and r["outgoing"].get(key) is not None]
        if not z:
            continue
        x,y=map(np.asarray,zip(*z))
        report[key]=dict(n=len(z),zero_rmse=np.sqrt(np.mean(x**2,axis=0)).tolist(),
                         model_rmse=np.sqrt(np.mean((x-y)**2,axis=0)).tolist(),
                         material_sign_agreement=[float(np.mean(np.sign(a[abs(a)>.15])==np.sign(b[abs(a)>.15])))
                                                  if np.any(abs(a)>.15) else None for a,b in zip(x.T,y.T)])
    return report


def fit_fold(train,test):
    labels=("action","learned","reduced")
    predictors={k:ridge(train,k,"legal") for k in labels}
    outbound={k:ridge(train,k,"velocity") for k in labels}
    for z in test:
        r=dict(z,predictions={},outgoing={})
        for k in MODELS:
            if k in predictors:
                v=predict(r,predictors[k],k)
                if v is not None:r["predictions"][k]=float(v)
            elif k in r["features"]:
                r["predictions"][k]=r["features"][k]
        for k in labels:
            v=predict(r,outbound[k],k)
            r["outgoing"][k]=None if v is None else v.tolist()
        yield r


def packs(rows):
    return dict(selected=len(rows),releases=len({r["release"] for r in rows}),
                receipts=len({r["receipt"] for r in rows}),
                grading={k:metrics(rows,k) for k in MODELS},native_exit=continuous(rows))


def run():
    seal()
    p=_read(archive.OUT)
    rows=[]
    for r in p["pairs"]:
        if usable(r):
            rows.append(dict(r,y=targets(r),features=optimizer_features(r)))
    full=[r for r in rows if r["public"] is not None]
    partial=[r for r in rows if r["public"] is None]
    results={"whole_release":{},"whole_study":{}}
    folds=[]
    for release in sorted({r["release"] for r in full}):
        test=[r for r in full if r["release"]==release]
        train=[r for r in full if not any(collision(r,t) for t in test)]
        folds.extend(fit_fold(train,test))
    results["whole_release"]=packs(folds)
    others={}
    for study in sorted({r["study"] for r in full}):
        test=[r for r in full if r["study"]==study]
        train=[r for r in full if r["study"]!=study and not any(collision(r,t) for t in test)]
        others[study]=list(fit_fold(train,test))
        results["whole_study"][study]=dict(train=len(train),**packs(others[study]))
    pool=sum(others.values(),[])
    results["whole_study_pooled"]=packs(pool)
    evaluated=list(fit_fold([r for r in full if not any(collision(r,t) for t in partial)],partial))
    results["only_partial_tt508"]=packs(evaluated)
    target=[r for r in evaluated if r["stock_second"]]
    results["tt503_rollin"]=packs(target)
    check=results["tt503_rollin"]["grading"]["reduced"]
    mixed=results["whole_study_pooled"]["grading"]
    stock=mixed["stock"]["pair_accuracy"]
    reduce=mixed["reduced"]["pair_accuracy"]
    results["physical_go"]=bool(check["baseline_comparisons"]>=8 and check["rescued"]-check["lost"]>=2
        and check["rescue_receipts"]>=2 and check["lost"]<=1 and reduce is not None and
        reduce>=max(stock,mixed["pitch"]["pair_accuracy"]))
    results["checked_protocol"]=_hash(PLAN)
    _write(ROOT/"transfer.json",results)
    # Identity and scores here permit exact audit of any selected contrast, never policy inputs.
    chosen=[dict(study=r["study"],release=r["release"],leg=r["leg"],tick=r["tick"],receipt=r["receipt"],
                 native_signed_legal_effect=r["y"][0],rho=r["predictions"],desired_response=r["outgoing"])
            for r in pool+evaluated]
    _write(ROOT/"crossfit-rows.json.gz",chosen)
    print({k:(results[k]["releases"],results[k]["receipts"]) for k in
        ("whole_release","whole_study_pooled","tt503_rollin")},results["physical_go"],flush=True)
    return results


if __name__=="__main__":
    ArgumentParser(description=__doc__).parse_args()
    run()
