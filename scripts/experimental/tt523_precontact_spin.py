"""Archive-only, release-held test of evaluator spin at the causal early TT503 cue."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import rankdata

ROOT=Path("artifacts")
OUT=ROOT/"tt523_precontact_spin"
STOCK=ROOT/"tt516_recurring_error"/"stock-corpus.json.gz"
HELD=ROOT/"tt519_fresh_replication"
PUBLIC=ROOT/"tt520_short_fault_risk"
KINDS=("legal","short","long")


def load(p):
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:
        return json.load(f)


def hash_(p):
    return sha256(p.read_bytes()).hexdigest()


def credit(o,p):
    if o["near_landed"]:
        return "legal"
    t=p["terminal"]["reason"]
    if o["near_contact"] and t in ("own_half","net"):
        return "short"
    if o["near_contact"] and t=="long_past_endline":
        return "long"
    return "other"


def add(r,o,events):
    t=r["tick"];now=t/60.
    far=o["far_contact"]["time"]
    bounce=o["near_bounce"]["time"]
    if o["near_contact"] and now>=o["near_contact"]["time"]:
        raise ValueError("Feature reads at or after actual near contact")
    dy=[e for e in events if e["kind"]=="separation" and
        e.get("collider")=="rival_racket" and far<=e["time"]<=now+1.e-9]
    if len(dy)!=1:
        raise ValueError("No unique available far departure at the precontact cue")
    # Do not reach forward to retrieve the spin printed by a future near bounce,
    # near touch, or outgoing separation. In flight this is stale ground truth.
    prev=dy[0]
    post=[e for e in events if e["kind"]=="separation" and e.get("collider")=="table"
          and bounce<=e["time"]<=min(now+1.e-9,bounce+.035)]
    if post:
        prev=post[0]
    first_rgb=2*int(np.ceil(bounce*30.-1.e-9))
    available_rgb=max(0,1+(t//2)-(first_rgb//2))
    r.update(spin=np.asarray(prev["spin"]),far_spin=np.asarray(dy[0]["spin"]),
             spin_lag_ms=1000.*(now-prev["time"]), post_bounce=bool(post),
             touched=o["near_contact"] is not None,
             downstream_frames_upper=int(available_rgb),
             cue_after_bounce_ms=1000.*(now-bounce),
             cue_before_contact_ms=None if o["near_contact"] is None else
                          1000.*(o["near_contact"]["time"]-now))
    return r


def train_rows():
    out=[]
    for g in load(STOCK)["rows"]:
        if g["source"]=="family" or not g["actual_native"]:
            continue
        A=np.array(g["actions"])
        for r,o in zip(g["receipt"],g["placements"]["delivered"],strict=True):
            c=r["cut"]
            if c is None:
                continue
            t=c["t"];u=A[t]
            q=np.asarray(c["q"][:5])
            prior=A[max(0,t-4):t].mean(axis=0)
            dq=(q-c["previous_q"][:5])/max(1,t-c["previous_tick"])
            rich=np.r_[c["key"],c["x"],q,dq,c["ref"][:5]-q,u[:5],prior[:5],c["age"]]
            out.append(add(dict(origin=g["id"],cluster=g["id"],tick=t,kind=r["kind"],
                  width=g["card"]["exposure"],rich=rich,archive=g.get("known_archive")),o,g["events"]))
    return out


def held_rows():
    out=[]
    for i in range(24):
        f=HELD/f"streak-{i:02d}-incumbent.json.gz"
        h=load(f)
        reference=load(PUBLIC/f"observed-{i:02d}.json")
        if reference["tape"]!=hash_(f) or not h["complete"]:
            raise ValueError("The public observations no longer correspond to the actual controls")
        public=iter(reference["examples"])
        cluster=h["points"][0]["card"]["id"]
        for p in h["points"]:
            arms=np.array(p["actions"])
            offered=p["placements"]["delivered"]
            for j,o in enumerate(offered):
                z=next(public)
                m=np.asarray(z["rich"])
                u,previous=m[25:30],m[30:35]
                # The public receipt stores the actual current command AND the
                # previous four. Match those exact signed values to the tape.
                start=int(np.ceil(o["far_contact"]["time"]*60.-1.e-8))
                terminal=(o["near_contact"]["time"] if o["near_contact"] else
                      offered[j+1]["far_contact"]["time"] if j+1<len(offered) else len(arms)/60.)
                stop=int(np.ceil(terminal*60.-1.e-8))
                ticks=[t for t in range(start,stop) if np.array_equal(arms[t,:5],u)
                           and np.array_equal(arms[max(0,t-4):t,:5].mean(0),previous)]
                if len(ticks)!=1 or z["origin"]!=p["card"]["id"] or z["kind"]!=credit(o,p):
                    raise ValueError("Unmatched receive cue or native score")
                out.append(add(dict(origin=z["origin"],cluster=cluster,tick=ticks[0],
                           kind=z["kind"],width=p["card"]["exposure"],rich=m),o,p["events"]))
        if next(public,None) is not None:
            raise ValueError("Public receipt alignment is incomplete")
    return out


def design(rows,use):
    x=np.asarray([r["rich"] for r in rows])
    if use=="geometry":
        return x[:,:4]
    if use=="public":
        return x
    w=np.asarray([r[use] for r in rows])
    return np.c_[x,w,np.linalg.norm(w,axis=1)]


def logistic(x,y,z,weights):
    x,z=np.c_[np.ones(len(x)),x],np.c_[np.ones(len(z)),z]
    penalty=4.*np.eye(x.shape[1]);penalty[0,0]=.01
    b=np.zeros(x.shape[1])
    weights=weights/weights.mean()
    for _ in range(12):
        p=expit(x@b)
        b+=np.linalg.solve(penalty+x.T@((p*(1-p)*weights)[:,None]*x),
                           x.T@((y-p)*weights)-penalty@b)
    return expit(z@b)


def score(train,test,method):
    rx=method.split("/")
    cache={}
    for target in KINDS:
        y=np.array([r["kind"]==target for r in train],int)
        for mode in rx[1:]:
            x,z=design(train,mode),design(test,mode)
            use=np.std(x,axis=0)>1e-7
            mu=np.mean(x,axis=0)[use];std=np.std(x,axis=0)[use]
            x,z=(x[:,use]-mu)/std,(z[:,use]-mu)/std
            if rx[0]=="ridge":
                count=Counter(r["cluster"] for r in train)
                w=np.array([1./count[r["cluster"]] for r in train])
                if len(set(y))<2:
                    p=np.full(len(test),y.mean())
                else:
                    p=logistic(x,y,z,w)
            elif rx[0]=="neighbor8":
                d=cdist(z,x,"sqeuclidean")
                k=min(8,len(y))
                ids=np.argsort(d,axis=1)[:,:k]
                d=np.take_along_axis(d,ids,axis=1)
                w=np.exp(-d/np.maximum(d[:,-1:],1.e-7))
                p=((w*y[ids]).sum(1)+5*y.mean())/(w.sum(1)+5)
            else:
                raise ValueError("Unknown preassigned model")
            cache.setdefault(mode,{})[target]=p
    return cache


def auc(y,p):
    n,pay=len(y),int(np.sum(y))
    if 0<pay<n:
        return float((rankdata(p)[y].sum()-pay*(pay+1)/2)/(pay*(n-pay)))
    return None


def summary(rows,preds):
    out={}
    for field in ("all","compact","lateral"):
        mask=np.array([field=="all" or r["width"]==field for r in rows])
        y=np.array([r["kind"] for r in rows])[mask]
        out[field]={}
        for mode,p in preds.items():
            out[field][mode]={}
            for category,v in p.items():
                flag=y==category;z=v[mask]
                out[field][mode][category]=dict(n=len(flag),positive=int(flag.sum()),
                       auc=auc(flag,z),brier=float(np.mean((z-flag)**2)),
                       top_fifth=int(flag[np.argsort(-z,kind="stable")[:int(np.ceil(len(flag)/5))]].sum()))
    return out


def loo(train,method,models):
    c=np.array([r["cluster"] for r in train])
    preds={key:{k:np.empty(len(train)) for k in KINDS} for key in models}
    for group in set(c):
        idx=c==group
        o=score([r for r,a in zip(train,idx) if not a],
                [r for r,a in zip(train,idx) if a],method)
        for key,p in o.items():
            for k,a in p.items():preds[key][k][idx]=a
    return preds


def bootstrap(rows,p,category):
    # Cluster by whole chronology; no individual stroke i.i.d. intervals.
    use=np.array([r["width"]=="lateral" for r in rows])
    y=np.array([r["kind"]==category for r in rows])
    roots=np.array([r["cluster"] for r in rows])
    blocks=[np.flatnonzero(use & (roots==x)) for x in sorted(set(roots[use]))]
    rng=np.random.default_rng(5231204)
    out=[]
    for _ in range(3000):
        sample=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        x=y[sample]
        if 0<x.sum()<len(x):
            out.append(auc(x,p["spin"][category][sample])-auc(x,p["public"][category][sample]))
    return np.quantile(out,[.025,.50,.975]).tolist()


def latency(rows):
    out={}
    for w in ("all","compact","lateral"):
        g=[r for r in rows if w=="all" or r["width"]==w]
        x=np.asarray([r["spin_lag_ms"] for r in g]);a=np.array([r["cue_after_bounce_ms"] for r in g])
        short=[r for r in g if r["kind"]=="short"]
        contact=[r["cue_before_contact_ms"] for r in g if r["touched"]]
        out[w]=dict(receipts=len(g),kind=dict(Counter(r["kind"] for r in g)),
              spin_lag_ms=np.quantile(x,[.1,.5,.9]).tolist(),spin_within_4_clocks=int((x<=4000/60).sum()),
              latest_is_table_separation=sum(r["post_bounce"] for r in g),
              cue_after_bounce_ms=np.quantile(a,[.1,.5,.9]).tolist(),cue_pre_bounce=int((a<0).sum()),
              contact_lead_ms=np.quantile(contact,[.1,.5,.9]).tolist(),
              short_with_recent_table_spin=sum(r["post_bounce"] for r in short),
              one_post_bounce_rgb_upper=sum(r["downstream_frames_upper"]>=1 for r in g),
              two_post_bounce_rgb_upper=sum(r["downstream_frames_upper"]>=2 for r in g),
              short_at_least_two_rgb_upper=sum(r["downstream_frames_upper"]>=2 for r in short))
    return out


def lateral_legal_against_each_fault(rows,p):
    # Diagnostic decomposition using the same fitted probabilities and no refit.
    out={}
    for loss in ("short","other"):
        use=np.array([r["width"]=="lateral" and r["kind"] in ("legal",loss) for r in rows])
        y=np.array([r["kind"]=="legal" for r in rows])[use]
        out[loss]=dict(n=len(y),failures=int((~y).sum()),
                       auc={name:auc(y,p[name]["legal"][use]) for name in ("public","spin")})
    return out


def proxy_audit(train):
    """Availability of an entirely public strict before/after jump in already saved TT512 optics."""
    p=ROOT/"tt512_protected_correction"/"reissued.json.gz"
    base={r["path"]:r for r in load(p)["rows"] if r["role"]=="base"}
    out=Counter()
    for row in train:
        tape=base.get(row["archive"])
        if tape is None:
            continue
        # At most the last 12 clocks before the current decision. Even clocks
        # supplied actual stereo frames; odd estimates are not new images.
        t=row["tick"]
        i=tape["tick"].index(t)
        if tape["id"]!=row["origin"] or not np.array_equal(tape["optics"][i],row["rich"][4:10]):
            raise ValueError("Public bounce record has a different state at the cue")
        obs=[(j,x) for j,x in zip(tape["tick"],tape["optics"],strict=True)
             if t-12<=j<=t and j%2==0 and x is not None and x[4]<-.9]
        if not obs:
            continue
        out["have_some_even_public_rows"]+=1
        out["short_with_some_even_rows"]+=int(row["kind"]=="short")
        for k,((i,a),(j,b)) in enumerate(zip(obs,obs[1:])):
            if j-i<=4 and min(a[2],b[2])<.94 and a[5]<-.5 and b[5]>.5 and b[1]<a[1]:
                out["one_each_side_causal_jump"]+=1
                if 0<k<len(obs)-2 and i-obs[k-1][0]<=4 and obs[k+2][0]-j<=4 and obs[k-1][1][5]<-.5 and obs[k+2][1][5]>.5:
                    out["two_each_side_causal_jump"]+=1
                break
    return dict(out)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train,held=train_rows(),held_rows()
    if len(train)!=270 or len(held)!=170 or {r["origin"] for r in train}&{r["origin"] for r in held}:
        raise ValueError("Preserve independent natural sample and all qualifying public cues")
    primary="ridge/geometry/public/spin/far_spin"
    models=primary.split("/")[1:]
    to=score(train,held,primary)
    lo=loo(train,primary,models)
    second="neighbor8/public/spin"
    nn=score(train,held,second)
    out=dict(training_origins=len(set(r["origin"] for r in train)),
          held_streams=len(set(r["cluster"] for r in held)),
          held_actual_origins=len(set(r["origin"] for r in held)),
          lo_release=summary(train,lo),held=summary(held,to),held_nearest_neighbor8=summary(held,nn),
          lateral_legal_against_each_fault={name:lateral_legal_against_each_fault(held,p)
                                           for name,p in (("ridge",to),("neighbor8",nn))},
          lateral_short_oracle_minus_public_auc_cluster95=bootstrap(held,to,"short"),
          lateral_legal_oracle_minus_public_auc_cluster95=bootstrap(held,to,"legal"),
          latency={name:latency(rows) for name,rows in (("training",train),("held",held))},
          public_jump_availability_subset=proxy_audit(train),
          inputs={str(STOCK):hash_(STOCK), str(PUBLIC/"protocol.json"):hash_(PUBLIC/"protocol.json"),
                  str(HELD/"protocol.json"):hash_(HELD/"protocol.json"),
                  str(ROOT/"tt512_protected_correction"/"reissued.json.gz"):
                    hash_(ROOT/"tt512_protected_correction"/"reissued.json.gz"),
                  **{str(f):hash_(f) for f in sorted(PUBLIC.glob("observed-*.json"))},
                  **{str(f):hash_(f) for f in sorted(HELD.glob("streak-*-incumbent.json.gz"))}})
    (OUT/"results.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
