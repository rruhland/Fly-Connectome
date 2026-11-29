"""Archive-only encoder disturbance qualification with whole-release holds."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

SOURCE = Path("artifacts/tt75/forward-only")
FILES = [SOURCE/f"fresh-{x}.json.gz" for x in ("stock","dense")]
ROOT = Path("artifacts/tt181_encoder_impact")
PLAN = ROOT/"protocol.json"
QUANTUM=2*np.pi/4096
SEED=181837219


def read(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        return json.load(stream)


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode()
    path.write_bytes(gzip.compress(payload,mtime=0) if path.suffix==".gz" else payload)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def seal():
    a,b=[read(f) for f in FILES]
    if a["cards"]!=b["cards"] or len(a["cards"])!=32:
        raise ValueError("Need the complete two existing streams")
    ids=np.array(sorted({c["id"] for c in a["cards"]}))
    groups=np.random.default_rng(SEED).permutation(ids).reshape(4,8).tolist()
    out=dict(files={str(f):digest(f) for f in FILES},folds=groups,quantum_radians=QUANTUM,
        split="Both controllers and every event from a measured release belong to the same fold. Each fold is held in turn, following fold calibrates a fixed threshold, and two remaining folds train.",
        gate="Only vision-taught quantized encoders can qualify. Relative to optics-only learned with the same labels and budget, improve event recall on touched misses by at least 0.15 at held same-phase FPR no more than 0.005 higher, or at least one tick median earlier on jointly called touches without a recall loss over 0.05 or FPR excess, or reduce forward/upward departure MAE by at least 20% on at least eight held touched-miss releases versus the same earlier-causal command/approach model. A positive speed result must also beat the direct raw 120 Hz reversal comparator on jointly observed touches. Lack of encoder/optical samples stays in denominators. No physical experiment launched from this archive-only tool.",
        scope="The retrospective optimistic fit may use factual contact or separation as labels, never features. The visually taught fit uses only delayed raw optical reversal and subsequent stereo travel for training labels, and ordinary actual command history and current encoders as features. Held native data define true timestamps, touches and departure velocities only. No threshold or feature sweep. Count post-contact first encoder clock, not command before impact.")
    if PLAN.exists() and read(PLAN)!=out:
        raise ValueError("Changed held folds or gate")
    write(PLAN,out)


def asrows(items,dim):
    return np.array([x if x is not None else [np.nan]*dim for x in items],dtype=float)


def native_clock(e):
    return int(np.ceil(e["time"]*60-1.e-6))


def optical(xyz, bridge=False):
    """Return raw held-frame features and delayed visual labels (no plant input)."""
    m=len(xyz)
    valid=np.isfinite(xyz).all(axis=1)
    features=np.zeros((m,14))
    turns=[]
    for k in range(1,m):
        ids=np.flatnonzero(valid[max(0,k-8):k+1])+max(0,k-8)
        features[k,0]=len(ids)/9
        if len(ids)<3:
            continue
        p=xyz[ids]
        speeds=np.diff(p,axis=0)*120/np.diff(ids)[:,None]
        early=speeds[:max(1,len(speeds)//2)].mean(axis=0)
        z=speeds[-1]
        features[k,1:]=np.r_[p[-1],z,early,z-early,(k-ids[-1])/120]
        # Two genuine consecutive good outgoing RGB slopes. Older valid data
        # must show the ball arriving toward the same near striking region.
        if (ids[-1]!=k or len(speeds)<4 or np.any(np.diff(ids[-3:])>2)
            or min(speeds[-2:,1])<.55
            or min(speeds[:-2,1])>-.7 or not -1.83<min(p[:,1])<-1.14):
            continue
        start=ids[int(np.argmin(p[:,1]))]
        if turns and start-turns[-1]["start_frame"]<20:
            continue
        turns.append(dict(start_frame=int(start),available_frame=k,
                          onset_tick=int((start+1)//2),clock_tick=int((k+1)//2)))
    # Delayed visual departures for teaching only, never forecast inputs.
    for turn in turns:
        s=turn["start_frame"]
        ids=np.flatnonzero(valid[s+2:min(s+8,m)])+s+2
        turn["velocity"]=None
        if len(ids)>=4 and max(np.diff(ids))<=2:
            t=(ids-ids.mean())/120
            y=xyz[ids].copy()
            # Forward component is measured over ~40 ms; compensate only
            # known gravity to refer vertical slope to early post-hit time.
            y[:,2]+=.5*9.81*((ids-s)/120)**2
            turn["velocity"]=(t@y/(t@t)).tolist()
            turn["velocity_available_frame"]=int(max(ids[-1],turn["available_frame"]))
    if bridge:
        turns=gap_teachers(xyz,valid)
    return features,turns


def gap_teachers(xyz,valid):
    """Use causally observed inbound/outbound rays separated by one opaque gap."""
    turns=[]
    for k in np.flatnonzero(valid):
        ids=np.flatnonzero(valid[max(0,k-23):k+1])+max(0,k-23)
        if len(ids)<6:
            continue
        post=ids[-3:]
        if max(np.diff(post))>2 or min(xyz[post,1])> -1.13:
            continue
        def fit(ids):
            dx=(ids-ids.mean())/120
            y=xyz[ids].copy()
            y[:,2]+=.5*9.81*((ids-ids[0])/120)**2
            return dx@y/(dx@dx),y.mean(0)
        v2,x2=fit(post)
        if v2[1]<=.55:
            continue
        for j in range(len(ids)-3,2,-1):
            pre=ids[j-3:j]
            if max(np.diff(pre))>2 or post[0]-pre[-1]>15 or xyz[pre[-1],1]>-1.13:
                continue
            v1,x1=fit(pre)
            if v1[1]>=-.70:
                continue
            z=(x2[1]-x1[1]+v1[1]*pre.mean()/120-v2[1]*post.mean()/120)/(v1[1]-v2[1])
            onset=z*120
            if not pre[-1]-1<=onset<=post[0]+1:
                continue
            depth=x1[1]+v1[1]*(z-pre.mean()/120)
            if not -1.83<depth<-1.14 or (turns and onset-turns[-1]["start_frame"]<20):
                break
            v2[2]+=(post[0]-onset)*9.81/120
            turns.append(dict(start_frame=float(onset),available_frame=int(k),onset_tick=int(np.ceil(onset/2)),
                              clock_tick=int((k+1)//2),velocity=v2.tolist(),velocity_available_frame=int(k)))
            break
    return turns


def body_design(q,r,u):
    h=np.arange(4,len(q))
    d=q[h-1]-q[h-2]; d2=q[h-2]-q[h-3]; d3=q[h-3]-q[h-4]
    err=r[h]-q[h-1]; err0=r[h-1]-q[h-1]
    y=q[h]-q[h-1]
    raw=np.c_[q[h-1],np.sin(q[h-1]),np.cos(q[h-1]),err,err0,d,d2,d3,u[h-1],u[h-2],
              err*abs(err),d*abs(d),d*err,u[h-1]*err,r[h]-r[h-1]]
    return raw,y


def collect(bridge=False):
    tapes=[]
    for lane,file in zip(("stock","dense"),FILES,strict=True):
        d=read(file)
        for card,r in zip(d["cards"],d["rows"],strict=True):
            obs=r["forward_observer"]
            n=len(r["actions"]); dec=obs["decisions"]; xyz=obs["public_points"]
            if [p["tick"] for p in dec]!=list(range(n)):
                raise ValueError("Decision q[t] does not precede issued u[t]")
            p=np.full((2*n+3,3),np.nan)
            for z in xyz:
                k=int(round(120*z["time"]))
                if abs(z["time"]-k/120)>1.e-6:
                    raise ValueError("RGB timing off the physical capture lattice")
                if z["point"] is not None:
                    p[k]=z["point"]
            v, turns=optical(p,bridge)
            q=np.array([x["encoders"][:5] for x in dec])
            ref=np.array([x["reference"][:5] for x in dec])
            action=np.array(r["actions"])[:,:5]
            legacy=asrows([x["prior"] for x in dec],6)
            cmd=np.zeros((n,25))
            base=np.zeros((n,10))
            allowed=np.zeros(n,bool)
            for t in range(4,n):
                cmd[t]=np.r_[action[t-1],action[t-2],action[t-3],ref[t],ref[t]-ref[t-1]]
                recent=[j for j in range(t-1,max(-1,t-6),-1)
                        if np.isfinite(legacy[j]).all() and legacy[j,4]<-.65]
                if recent:
                    j=recent[0]; z=legacy[j]; dt=(t-j)/60
                    allowed[t]=-1.81<z[1]<-.88
                    base[t]=np.r_[z,dt,z[:3]+z[3:]*dt]
            offers=[]
            native_all=[e for e in r["events"] if e["kind"]=="contact" and e["side"]==1]
            for j,z in enumerate(r["placements"]["delivered"]):
                h=z["near_contact"]
                first=native_clock(z["far_contact"])
                following=r["placements"]["delivered"][j+1:j+2]
                stop=native_clock(following[0]["far_contact"]) if following else n
                if h is None:
                    eligible=[t for t in range(max(4,first),min(stop,n)) if allowed[t]]
                    fixed=min(eligible,key=lambda t:abs(base[t,8]+1.54)) if eligible else None
                    offers.append(dict(leg=j,paid=False,contact=False,first=first,stop=stop,near_depth_clock=fixed))
                    continue
                t=native_clock(h)
                after=[e for e in r["events"] if h["time"]<=e["time"]<=h["time"]+.12
                       and e["kind"]=="separation" and e["collider"]=="learner_racket"]
                separation=after[0] if after else None
                offers.append(dict(leg=j,paid=bool(z["near_landed"]),contact=True,
                                   time=h["time"],step=h["step"],tick=t,
                                   early_rgb=int(np.isfinite(p[int(np.ceil(120*h["time"]-1.e-6)):min(2*n+1,int(np.ceil(120*h["time"]-1.e-6))+4)]).all(axis=1).sum()),
                                   departure=None if separation is None else separation["velocity"],
                                   separation_time=None if separation is None else separation["time"]))
            h=np.arange(4,n)
            tapes.append(dict(id=card["id"],lane=lane,n=n,body={
                "raw":body_design(q,ref,action),"12bit":body_design(QUANTUM*np.rint(q/QUANTUM),ref,action)},
                opt=v[2*h], base=base[h],cmd=cmd[h],eligible=allowed[h], offers=offers,
                native_count=len(native_all), all_contact_ticks=np.array([native_clock(e) for e in native_all]),
                turns=turns))
    return tapes


def normal(x):
    a=x.mean(0); b=np.maximum(x.std(0),1.e-4)
    return a,b


def scaled(x,a,b):
    return np.clip((x-a)/b,-10,10)


def least(z,y,ridge,w=None):
    w=np.ones(len(z)) if w is None else w
    m=z.T@(w[:,None]*z)
    reg=np.eye(m.shape[0])*ridge
    reg[0,0]=1.e-5
    return np.linalg.solve(m+reg,z.T@(w[:,None]*y))


def body_fit(train,mode):
    x=np.concatenate([t["body"][mode][0] for t in train]); y=np.concatenate([t["body"][mode][1] for t in train])
    center,width=normal(x)
    z=np.c_[np.ones(len(x)),scaled(x,center,width)]
    w=np.ones(len(x))
    for _ in range(4):
        coef=least(z,y,1.,w)
        errors=np.linalg.norm(y-z@coef,axis=1)
        w=np.minimum(1.,(2*np.median(errors)+1.e-5)/np.maximum(errors,1.e-6))
    return center,width,coef


def residual(t,mode,fit):
    x,y=t["body"][mode]; a,b,w=fit
    err=y-np.c_[np.ones(len(x)),scaled(x,a,b)]@w
    z=np.vstack([np.zeros(5),err])[:len(err)]
    return np.c_[err,abs(err),err-z,abs(err-z),np.linalg.norm(err,axis=1),np.linalg.norm(z,axis=1)]


def common(t):
    return np.c_[t["base"],t["cmd"]]


def choose(t,mode,res):
    x=t["base"]; u=t["cmd"]; v=t["opt"]
    variants={"approach":x,"command":u,"phase":common(t),"phase+raw":np.c_[x,u,res["raw"]],
              "phase+12bit":np.c_[x,u,res["12bit"]],"vision":np.c_[x,u,v],
              "vision+12bit":np.c_[x,u,v,res["12bit"]]}
    return variants[mode]


def rail(t,label):
    n=max(0,t["n"]-4)
    y=np.zeros(n,bool); mask=t["eligible"].copy()
    h=[x["tick"] for x in t["offers"] if x["contact"]] if label=="native" else [x["onset_tick"] for x in t["turns"]]
    clean=t["all_contact_ticks"] if label=="native" else h
    # Only the first observable sample is the contact target. Nearby controls
    # are not true negatives and are excluded from fitting/calibrating.
    for k in clean:
        center=k-4
        mask[max(0,center-2):max(0,min(n,center+3))]=False
    for k in h:
        if 4<=k<t["n"]:
            y[k-4]=True
            mask[k-4]=t["eligible"][k-4]
    return y,mask


def prepare(tapes,feats,labels):
    X=[]; Y=[]
    for t,x in zip(tapes,feats,strict=True):
        y,mask=rail(t,labels)
        X.append(x[mask]); Y.append(y[mask])
    return np.concatenate(X),np.concatenate(Y)


def clf(x,y):
    if len(np.unique(y))!=2:
        raise ValueError("No distinct positives and negatives for the fold")
    mean,scale=normal(x)
    def basis(x):
        v=scaled(x,mean,scale)
        return np.c_[np.ones(len(v)),v,v*abs(v)]
    z=basis(x); yf=y.astype(float)
    w=np.where(y,.5/y.sum(),.5/(~y).sum())
    reg=np.r_[0.00001,np.full(z.shape[1]-1,.008)]
    def obj(b):
        pred=z@b
        return float(w@(np.logaddexp(0,pred)-yf*pred)+.5*(reg*b)@b),z.T@(w*(expit(pred)-yf))+reg*b
    sol=minimize(obj,np.zeros(z.shape[1]),method="L-BFGS-B",jac=True,options=dict(maxiter=110))
    return lambda h: basis(h)@sol.x


def roc(y,s):
    p,n=int(y.sum()),int((~y).sum())
    if not p or not n:
        return None
    return float((rankdata(s)[y].sum()-p*(p+1)/2)/(p*n))


def outcome(t,s,threshold):
    y,eligible=rail(t,"native")
    alarm=np.flatnonzero(t["eligible"] & (s>threshold))+4
    turn_times=np.array([v["available_frame"]/120 for v in t["turns"]])
    ps=[]
    for v in t["offers"]:
        if not v["contact"]:
            continue
        k=v["tick"]
        known=4<=k<t["n"]
        can=known and t["eligible"][k-4]
        seen=alarm[(alarm>=k)&(alarm<=k+2)]
        vis=turn_times[(turn_times>=v["time"]-1.e-6)&(turn_times<=(k+4)/60)]
        late=turn_times[(turn_times>=v["time"]-1.e-6)&(turn_times<=v["time"]+.120)]
        ps.append(dict(leg=v["leg"],paid=v["paid"],latest=t["n"]-1,first_observable=k,
                       observable=known,eligible=bool(can),tick=None if not len(seen) else int(seen[0]),
                       early_rgb=v["early_rgb"],late_optical_time=None if not len(late) else float(late[0]),
                       optical_time=None if not len(vis) else float(vis[0]),actual_time=v["time"]))
    misses=[]
    for v in t["offers"]:
        if v["contact"]:
            continue
        k=v["near_depth_clock"]
        misses.append(dict(leg=v["leg"], depth_clock=k,
                           fooled_at_near_depth=False if k is None else bool(np.any(np.abs(alarm-k)<=2)),
                           any_approach_false_alarm=bool(np.any((alarm>=v["first"])&(alarm<v["stop"])))))
    return dict(id=t["id"],lane=t["lane"],positives=ps,negative_ticks=int((eligible & ~y).sum()),
                false_alarms=int(((s>threshold)&eligible&~y).sum()),
                untouched=misses)


def rate(n,d):
    return None if not d else n/d


def aggregate(rows):
    p=[x for r in rows for x in r["positives"]]
    seen=[v for v in p if v["tick"] is not None]
    touched_miss=[v for v in p if not v["paid"]]
    paired=[v for v in seen if v["optical_time"] is not None]
    sparse=[v for v in p if v["early_rgb"]<2]
    untouched=[v for r in rows for v in r["untouched"]]
    delays=[(v["tick"]/60-v["actual_time"])*1000 for v in seen]
    advantage=[(v["optical_time"]-v["tick"]/60)*1000 for v in paired]
    q=lambda x:None if not x else float(np.median(x))
    return dict(all_touches=len(p),native_samples_missing=sum(not v["observable"] for v in p),
                first_sample_phase_eligible=sum(v["eligible"] for v in p),recall=rate(len(seen),len(p)),
                misses_touched=len(touched_miss),misses_found=sum(v["tick"] is not None for v in touched_miss),
                miss_recall=rate(sum(v["tick"] is not None for v in touched_miss),len(touched_miss)),
                camera_detected=sum(v["optical_time"] is not None for v in p),
                camera_misses_found=sum(v["optical_time"] is not None for v in touched_miss),
                camera_detected_by_120ms=sum(v["late_optical_time"] is not None for v in p),
                touched_miss_camera_by_120ms=sum(v["late_optical_time"] is not None for v in touched_miss),
                fewer_than_two_early_rgb=len(sparse),fewer_than_two_early_rgb_found=sum(v["tick"] is not None for v in sparse),
                camera_no_label_and_end_within_4_ticks=sum(v["late_optical_time"] is None and v["latest"]-v["first_observable"]<4 for v in p),
                untouched_misses=len(untouched),untouched_depth_clocks=sum(v["depth_clock"] is not None for v in untouched),
                untouched_fooled_at_near_depth=sum(v["fooled_at_near_depth"] for v in untouched),
                untouched_any_false_alarm=sum(v["any_approach_false_alarm"] for v in untouched),
                false_alarms=sum(r["false_alarms"] for r in rows),negative_ticks=sum(r["negative_ticks"] for r in rows),
                fpr=rate(sum(r["false_alarms"] for r in rows),sum(r["negative_ticks"] for r in rows)),
                median_delay_ms=q(delays),paired_vs_visual_n=len(advantage),median_visual_lead_ms=q(advantage),
                earlier_than_visual=sum(v>1.e-6 for v in advantage))


def departures(t,f,label):
    if label=="native":
        return [(v["tick"],v["departure"],v) for v in t["offers"]
                if v["contact"] and v["departure"] is not None and 4<=v["tick"]<t["n"]]
    return [(v["onset_tick"],v["velocity"],v) for v in t["turns"]
            if v["velocity"] is not None and 4<=v["onset_tick"]<t["n"] and t["eligible"][v["onset_tick"]-4]]


def directional_prediction(train,test,mode,ft,fs,label):
    q=[(x[k-4],y) for t,x in zip(train,ft,strict=True) for k,y,_ in departures(t,x,label)]
    x,y=map(np.asarray,zip(*q,strict=True)); center,width=normal(x)
    beta=least(np.c_[np.ones(len(x)),scaled(x,center,width)],y,25.)
    out=[]
    for t,x in zip(test,fs,strict=True):
        for k,y,v in departures(t,x,"native"):
            pred=np.r_[1.,scaled(x[k-4],center,width)]@beta
            out.append(dict(id=t["id"],lane=t["lane"],leg=v["leg"],paid=v["paid"],truth=y,pred=pred.tolist()))
    return out


def direction_metrics(rows):
    def metric(r):
        if not r:
            return None
        x=np.array([t["truth"] for t in r])[:,1:]; y=np.array([t["pred"] for t in r])[:,1:]
        return dict(n=len(r),releases=len({v["id"] for v in r}),truth_positive=(x>0).sum(0).tolist(),
                    mae_mps=abs(x-y).mean(0).tolist(),sign_accuracy=((x>0)==(y>0)).mean(0).tolist())
    return dict(all=metric(rows),unpaid=metric([r for r in rows if not r["paid"]]))


def visible_departures(tapes):
    out=[]
    for t in tapes:
        for p in t["offers"]:
            if not p["contact"] or p["departure"] is None:
                continue
            turns=[v for v in t["turns"] if v["velocity"] is not None and
                   abs(v["start_frame"]/120-p["time"])<=.028 and v["velocity_available_frame"]/120>=p["time"]]
            if turns:
                v=min(turns,key=lambda x:x["velocity_available_frame"])
                out.append(dict(id=t["id"],lane=t["lane"],leg=p["leg"],paid=p["paid"],truth=p["departure"],pred=v["velocity"],
                                latency_ms=1000*(v["velocity_available_frame"]/120-p["time"])))
    return out


def analyze(bridge=False):
    s=read(PLAN)
    if any(digest(Path(k))!=v for k,v in s["files"].items()):
        raise ValueError("Changed optical/control archive")
    cpu=process_time()
    tapes=collect(bridge)
    kinds=("approach","command","phase","phase+raw","phase+12bit","vision","vision+12bit")
    all_runs={}; dirs={}; folds=s["folds"]
    errors={"raw":[],"12bit":[]}
    for i,held in enumerate(folds):
        fit=[t for t in tapes if t["id"] not in held+folds[(i+1)%4]]
        cal=[t for t in tapes if t["id"] in folds[(i+1)%4]]
        test=[t for t in tapes if t["id"] in held]
        fits={m:body_fit(fit,m) for m in errors}
        def caches(t):
            res={m:residual(t,m,fits[m]) for m in fits}
            return {k:choose(t,k,res) for k in kinds},res
        def sets(g):
            return [caches(t)[0] for t in g]
        tr,ca,te=sets(fit),sets(cal),sets(test)
        for t in test:
            _,rs=caches(t)
            for m,err in rs.items():
                active=np.flatnonzero(t["eligible"])
                errors[m].extend(np.linalg.norm(err[active,:5],axis=1).tolist())
        for target in ("native","visual"):
            for k in kinds:
                if target=="visual" and k not in ("phase","phase+12bit","vision","vision+12bit"):
                    continue
                key=target+":"+k
                a,b,c=([x[k] for x in z] for z in (tr,ca,te))
                x,y=prepare(fit,a,target)
                model=clf(x,y)
                cx,cy=prepare(cal,b,target)
                threshold=float(np.quantile(model(cx[~cy]),.99))
                for t,h in zip(test,c,strict=True):
                    po=outcome(t,model(h),threshold)
                    truth,valid=rail(t,"native")
                    po["rank_target"]=truth[valid].astype(int).tolist()
                    po["rank_score"]=model(h[valid]).tolist()
                    all_runs.setdefault(key,[]).append(po)
                if k in ("phase","phase+12bit","vision","vision+12bit"):
                    dirs.setdefault(key,[]).extend(directional_prediction(fit,test,k,a,c,target))
    modes={}
    for name,rows in all_runs.items():
        modes[name]=aggregate(rows)
        y=np.concatenate([r.pop("rank_target") for r in rows],axis=0).astype(bool)
        x=np.concatenate([r.pop("rank_score") for r in rows],axis=0)
        modes[name]["auc"]=roc(y,x)
    a,b=(all_runs["visual:"+k] for k in ("vision","vision+12bit"))
    latency=[]
    for u,v in zip(a,b,strict=True):
        for x,y in zip(u["positives"],v["positives"],strict=True):
            if x["tick"] is not None and y["tick"] is not None:
                latency.append(x["tick"]-y["tick"])
    dirs["later_optical_measurement"]=visible_departures(tapes)
    aggregate_values={k:direction_metrics(x) for k,x in dirs.items()}
    agg_late=aggregate_values["later_optical_measurement"]
    late=dirs["later_optical_measurement"]
    any_late=[r["latency_ms"] for r in late]
    unpaid_late=[r["latency_ms"] for r in late if not r["paid"]]
    agg_late["median_delay_ms"]=None if not any_late else float(np.median(any_late))
    agg_late["unpaid_median_delay_ms"]=None if not unpaid_late else float(np.median(unpaid_late))
    base=modes["visual:vision"]; enh=modes["visual:vision+12bit"]
    timing=dict(n=len(latency),median_ticks_earlier=None if not latency else float(np.median(latency)),
                n_earlier=sum(x>0 for x in latency),n_later=sum(x<0 for x in latency))
    dbase=aggregate_values["visual:phase"]["unpaid"]; denh=aggregate_values["visual:phase+12bit"]["unpaid"]
    regression=bool(denh is not None and denh["releases"]>=8 and any(a<=.8*b for a,b in zip(denh["mae_mps"],dbase["mae_mps"],strict=True)))
    good_fpr=enh["fpr"]<=base["fpr"]+.005
    gate=dict(miss=bool(good_fpr and enh["miss_recall"]>=base["miss_recall"]+.15),
              speed=bool(good_fpr and timing["n"]>0 and timing["median_ticks_earlier"]>=1 and
                         enh["recall"]>=base["recall"]-.05 and enh["median_visual_lead_ms"] is not None and enh["median_visual_lead_ms"]>0),
              direction=regression)
    print(modes["visual:vision"],modes["visual:vision+12bit"],timing,gate,flush=True)
    suffix="-gap" if bridge else ""
    write(ROOT/f"results{suffix}.json",dict(plan=digest(PLAN),analysis_code=digest(Path(__file__)),all_actual_controls=sum(t["n"] for t in tapes),
           visual_teacher="deterministic piecewise depth-ray crossing across up to 125 ms missing stereo" if bridge else "recent two positive raw stereo slopes", surveyed_after_primary=bool(bridge),
           native_contact_records=sum(t["native_count"] for t in tapes),n_tapes=len(tapes),native_ticks_executed=0,
           encoder_innovation_mrad={k:(1000*np.quantile(v,[.1,.5,.9])).tolist() for k,v in errors.items()},
           approaches=dict(no_touch=sum(not v["contact"] for t in tapes for v in t["offers"]),
                           touched=sum(v["contact"] for t in tapes for v in t["offers"]),
                           touched_miss=sum(v["contact"] and not v["paid"] for t in tapes for v in t["offers"]),
                           missing_native_departure_on_touched_miss=sum(v["contact"] and not v["paid"] and v["departure"] is None for t in tapes for v in t["offers"])),
           detection=modes,direction=aggregate_values, public_vs_combined_latency=timing,gate=gate,
           work_s=process_time()-cpu))
    write(ROOT/f"receipts{suffix}.json.gz",dict(detections=all_runs,directions=dirs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("seal","analyze","gap"))
    a=p.parse_args()
    seal() if a.phase=="seal" else analyze(a.phase=="gap")
