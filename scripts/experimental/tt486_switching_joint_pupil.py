"""A switching autoregressive direct joint pupil, trained on actual played teacher tapes."""
from argparse import ArgumentParser
from collections import deque
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
from scipy.special import softmax

from . import tt476_teacher_capacity as source
from . import tt478_short_footwork as opponent
from . import tt460_opening_repertoire as alignment
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path("artifacts/tt486_switching_joint_pupil")
PLAN=ROOT/"protocol.json"
MODEL=ROOT/"readout.npz"
FIT=ROOT/"fit.json"
SEED=4861204
MODES=4
STEPS=4
WIDTH=48
ROLES=("incumbent","latch","switch")
HOT=16
DT=1./60.


def seal():
    if PLAN.exists():
        z=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in z["pins"].items()):
            raise ValueError("Changed registered teacher tape or opponent")
        return z
    ROOT.mkdir(exist_ok=True)
    x=source.seal(); inputs=[source.ROOT/"teacher"/f"{c['index']:03d}.json.gz" for c in x["assessment"]]
    if any(not t.is_file() for t in inputs):raise ValueError("Need all final TT476 tapes, not an outcome-selected subset")
    allocation=source.direct.prior.seal(ROOT/"allocation.json",Path(__file__),SEED,5,486)
    deck=[]
    for w in ("compact","lateral"):
        deck.extend([c for c in allocation["assessment"] if c["exposure"]==w][:6])
    rng=np.random.default_rng(SEED+42);rng.shuffle(deck)
    deck=[dict(c,index=i) for i,c in enumerate(deck)]
    already={r["id"] for r in x["assessment"]}
    if (len(deck)!=12 or len({r["id"] for r in deck})!=12 or any(c["id"] in already for c in deck)):
        raise ValueError("Unexpected or inherited test launch")
    witness=[]
    # Older competent controls, sealed externally to the teacher fit and never used as motor targets.
    audit=_read(source.direct.PLAN)
    q=_read(source.direct.ROOT/"fresh-games.json.gz")
    rows={r["id"]:r for r in q["rows"]}
    possible=[c for c in audit["assessment"] if rows[c["id"]]["after"]["grade"]["opening"]==1
              and c["id"] not in already and c["id"] not in {r["id"] for r in deck}]
    if len(possible)<2:raise ValueError("Need older paid controls for the incumbent")
    witness=list(possible[:2])
    doc=dict(teacher=list(map(str,inputs)),pins={str(f):_hash(f) for f in
           (*inputs,source.PLAN,source.direct.lesson.MODEL,Path(opponent.__file__),source.G.COURSE.OPTIC,
            Path("artifacts/tt478_short_footwork/qualification-results.json"))},
        home=x["ready"],assessment=deck,retention=witness,
        shots={**allocation["shots"],**{str(c["id"]):audit["shots"][str(c["id"])] for c in witness}},
        method="All observed controls from all twelve TT476 native teacher points. Conditional switching action emissions, "
               "a learned sticky transition and an observation-only causal mode posterior, compared to the same heads "
               "latched on their first visible body cue. No mode identity or stroke is prescribed.",
        protection="TT458 retains the opening and any point with no legal opening. On later approaches the pupil may act "
                   "only when its causal state is within support and agrees on a motor mode. Preserve the exact same "
                   "public observations, actuator rails and physically powered TT478. The pupil never queries the teacher.",
        diagnostic="Three grouped release exclusions. Distinguish actual causal filter, first-cue latch, single regression, "
                   "and an unreachable action-labeled offline oracle. Native touch clock evaluates errors only, not a fit input.")
    _write(PLAN,doc);return doc


B_CENTER=np.array([0.,-.52,1.,0.,0.,0.])
B_SCALE=np.array([.30,.70,.26,1.60,3.7,2.9])


class State:
    """Public sensory prefix, completed encoder motions, and actual issued reference changes."""
    def __init__(self,home):
        self.home=np.asarray(home)[:5];self.reset()
    def reset(self):
        self.history=deque(maxlen=9);self.last=None;self.past_q=None;self.past_r=None
        self.age=15
    def sample(self,x,q,r,stride):
        q,r=(np.asarray(x)[:5] for x in (q,r))
        has=x is not None and np.isfinite(x).all()
        current=np.clip((np.asarray(x)-B_CENTER)/B_SCALE,-4.,4.) if has else None
        older=self.last
        if has:self.last=current;self.age=0
        else:self.age+=1
        f=self.last if self.last is not None and self.age<11 else np.zeros(6)
        old=self.history[0] if len(self.history)>3 else f
        self.history.append(f.copy())
        d=(q-self.past_q)/.054 if self.past_q is not None else np.zeros(5)
        u=(r-self.past_r)/np.asarray(stride)[:5] if self.past_r is not None else np.zeros(5)
        self.past_q=q.copy();self.past_r=r.copy()
        return np.clip(np.r_[f,f-old,current-older if has and older is not None else np.zeros(6),
                            (q-self.home)/.42, d,(r-q)/.20,u/.8,min(self.age,11)/11.,has],-5.,5.)


def training():
    p=seal(); stride=np.asarray(source.motor.WORLD[0][1][2]) if source.motor.WORLD is not None else None
    if stride is None:
        # The same installed normalized increment convention audited in TT480.
        from .tt480_coach_fit import stride as learning_stride
        stride=np.asarray(learning_stride())
    X=[];Y=[];Group=[];blocks=[];span=[];late=[];active=[];hints=[];ids=[]
    n=0
    for fn in p["teacher"]:
        row=_read(Path(fn));idx=row["id"];r=row["record"];w=row["summary"]
        z=r["public_demonstration"];a=np.asarray(r["actions"]);dt=w["control_dt"]
        sensor=State(p["home"])
        if len(z)!=len(a):raise ValueError("Unaligned teaching clocks")
        x=np.stack([sensor.sample(d["x"],d["q"],d["ref"],stride) for d in z])
        # True receipt contact is an evaluation annotation, never a fitting feature or target.
        l=np.zeros(len(x),bool); amb=np.zeros(len(x),bool)
        for p0 in r["placements"]["delivered"]:
            hit=p0["near_contact"]
            if not hit:continue
            j=int(np.floor(hit["time"]/dt+1.e-7));l[max(0,j-9):j+1]=True
            amb[max(0,j-27):max(0,j-9)]=True
        # Sequences reset at the visible public arm scoring boundary, never at a native contact.
        cuts=[0];far_now=False
        for e in r["events"]:
            if e["kind"]!="legal_return":continue
            if e["side"]==-1:far_now=True
            elif e["side"]==1 and far_now:
                j=min(len(x),int(np.ceil((e["time"]-1.e-8)/dt)))
                if j>cuts[-1]:cuts.append(j)
                far_now=False
        if cuts[-1]<len(x):cuts.append(len(x))
        blocks.extend((n+i,n+j,idx) for i,j in zip(cuts,cuts[1:]) if i<j)
        X.append(x);Y.append(a);Group.append(np.full(len(x),idx));span.append(np.full(len(x),len(x)))
        late.append(l);hints.append(amb);ids.append(idx)
        active.append(np.array([d["x"] is not None and d["x"][4]<-.9 and -.1>d["x"][1]>-1.54 for d in z]))
        n+=len(x)
    if n!=117026:raise ValueError("Changed complete native source data")
    return tuple(map(np.concatenate,(X,Y,Group,span,late,hints,active))),blocks,ids,stride


def basis(X):
    rng=np.random.default_rng(SEED)
    return dict(center=np.mean(X,0),scale=np.maximum(np.std(X,0),.18),
                support_scale=np.maximum(np.std(X,0),.20),
                projection=rng.normal(size=(X.shape[1],WIDTH))*(1.25/np.sqrt(X.shape[1])),
                offset=rng.uniform(-1.,1.,WIDTH))


def transform(X,d):
    z=np.clip((np.atleast_2d(X)-d["center"])/d["scale"],-5.,5.)
    return np.c_[np.ones(len(z)),z,np.tanh(z@d["projection"]+d["offset"])]


def ridge(A,Y,w,lam,prior=None,shrink=0.):
    A=np.asarray(A); gram=A.T@(A*w[:,None]); V=A.T@(Y*w[:,None])
    gram.flat[::len(gram)+1]+=lam+shrink
    if prior is not None:V+=shrink*prior
    return np.linalg.solve(gram,V)


def train_weight(span,active):
    w=np.sqrt(np.median(span)/span)*np.where(active,1.35,.42)
    return w/np.mean(w)


def packed_indices(blocks):
    longest=max(j-i for i,j,_ in blocks)
    length=np.array([j-i for i,j,_ in blocks])
    ids=np.array([i for i,j,_ in blocks])[:,None]+np.arange(longest)[None,:]
    valid=np.arange(longest)[None,:]<length[:,None]
    return np.where(valid,ids,0),valid


def baum(emission, A, pi, lookup, valid):
    """Scaled, batched forward/backward E step across public-score segments."""
    k=A.shape[0];length=lookup.shape[1];n=len(lookup)
    E=emission[lookup];alpha=np.zeros((n,length,k));norm=np.ones((n,length))
    z=E[:,0]*pi;norm[:,0]=z.sum(axis=1);alpha[:,0]=z/norm[:,0,None]
    for t in range(1,length):
        z=(alpha[:,t-1]@A)*E[:,t]
        f=valid[:,t];norm[:,t]=np.where(f,z.sum(axis=1),1.)
        alpha[:,t]=np.where(f[:,None],z/norm[:,t,None],alpha[:,t-1])
    beta=np.ones((n,k));trans=np.zeros_like(A);G=np.zeros((len(emission),k))
    for t in range(length-1,-1,-1):
        f=valid[:,t]
        u=alpha[:,t]*beta;u=u/np.maximum(1.e-80,u.sum(axis=1,keepdims=True))
        G[lookup[f,t]]=u[f]
        if t:
            v=E[:,t]*beta/norm[:,t,None]
            trans+=((alpha[f,t-1].T@v[f])*A)
            beta=np.where(f[:,None],v@A.T,beta)
    return G,trans,float(np.log(norm).sum())


def posterior_step(prev, A, start, likelihood_logits, restart=False):
    u=(start if restart else prev@A)*np.exp(np.clip(likelihood_logits,-6.,6.)-max(likelihood_logits))
    return u/max(u.sum(),1.e-80)


def estimate(raw,Y,span,active,blocks):
    rng=np.random.default_rng(SEED)
    proj=basis(raw);A=transform(raw,proj);weight=train_weight(span,active)
    single=ridge(A,Y,weight,2.)
    e=Y-A@single
    mean=e.copy()
    for start,end,g in blocks:
        s=np.vstack((np.zeros((1,e.shape[1])),np.cumsum(e[start:end],axis=0)))
        ix=np.arange(end-start)
        k=np.maximum(0,ix-2);j=np.minimum(len(ix),ix+3)
        mean[start:end]=(s[j]-s[k])/(j-k)[:,None]
    samples=rng.choice(len(raw),min(8500,len(raw)),replace=False,p=weight/weight.sum())
    loc,_=kmeans2(mean[samples],MODES,iter=18,minit="++",seed=SEED)
    label=np.argmin(np.sum((mean[:,None,:]-loc)**2,axis=2),axis=1)
    G=.03+.88*np.eye(MODES)[label]
    M=np.eye(MODES)*.88+np.ones((MODES,MODES))*.03
    pi=np.full(MODES,1/MODES)
    lookup,valid=packed_indices(blocks)
    hist=[]
    for _ in range(STEPS):
        W=np.stack([ridge(A,Y,weight*G[:,k],2.8,single,1.2) for k in range(MODES)])
        y=np.einsum("nd,kdc->nkc",A,W,optimize=True)
        diff=(Y[:,None,:]-y)**2
        var=np.maximum(np.einsum("nk,nkc->kc",G*weight[:,None],diff)/
                       np.maximum(.1,np.sum(G*weight[:,None],axis=0)[:,None]),.09**2)
        logits=-.5*(np.sum(diff/var[None,:,:],axis=2)+np.log(var).sum(axis=1)[None,:])
        E=np.exp(np.maximum(-36.,logits-logits.max(axis=1,keepdims=True)))
        G,T,l=baum(E,M,pi,lookup,valid)
        T=T+.7+np.eye(MODES)*12.
        M=T/T.sum(axis=1,keepdims=True)
        pi=np.mean(G[lookup[:,0]],axis=0)+.015
        pi/=pi.sum()
        hist.append(dict(likelihood_shifted_by_observation=float(l),dwell=np.diag(M).tolist(),
                         mass=np.mean(G,axis=0).tolist()))
    W=np.stack([ridge(A,Y,weight*G[:,k],2.8,single,1.2) for k in range(MODES)])
    prior=np.zeros_like(G)
    for i,j,_ in blocks:
        prior[i]=pi;prior[i+1:j]=G[i:j-1]@M
    target=np.log(.02+.92*G)-np.log(.02+.92*prior)
    target=np.clip(target-target.mean(axis=1,keepdims=True),-3.7,3.7)
    gate=ridge(A,target,weight,8.)
    return dict(**proj,single=single,heads=W,matrix=M,start=pi,gate=gate),hist


def predict(model,raw,y,blocks,active):
    X=transform(raw,model)
    all_modes=np.einsum("nd,kdc->nkc",X,model["heads"],optimize=True)
    visible=X@model["gate"]
    switch=np.zeros(len(X),int);latch=switch.copy();instant=switch.copy()
    confidence=np.zeros(len(X));I=model["start"];A=model["matrix"]
    for i,j,_ in blocks:
        p=I;chosen=None
        for t in range(i,j):
            p=posterior_step(p,A,I,.84*visible[t],t==i)
            switch[t]=int(np.argmax(p));confidence[t]=np.max(p)
            instant[t]=int(np.argmax(visible[t]))
            if chosen is None and active[t]:chosen=int(np.argmax(p))
            latch[t]=chosen if chosen is not None else switch[t]
    ix=np.arange(len(X))
    oracle=np.argmin(np.mean((y[:,None,:]-all_modes)**2,axis=-1),axis=-1)
    return {"single":X@model["single"],"instant":all_modes[ix,instant],"latch":all_modes[ix,latch],
            "switch":all_modes[ix,switch],"oracle":all_modes[ix,oracle]}, confidence


def project_subset(data,blocks,ids):
    take=np.isin(data[2],ids)
    pos=np.cumsum(take)-1
    b=[(int(pos[i]),int(pos[j-1])+1,k) for i,j,k in blocks if k in ids]
    return tuple(x[take] for x in data),b


def measurements(pred,y,group,late,before,active):
    out={}
    for m,a in pred.items():
        rows=[]
        for z in np.unique(group):
            select=group==z;d={}
            for name,s in (("inward",active),("last10",late),("preceding",before)):
                f=select&s
                valid=f[:,None] & (abs(y)>=.20)
                if not np.any(valid):continue
                d[name]=dict(opposite_n=int(np.sum((a*y<0)&valid)),active_n=int(np.sum(valid)),
                             opposite=float(np.sum((a*y<0)&valid)/np.sum(valid)),
                             rms=float(np.sqrt(np.mean((a[valid]-y[valid])**2))))
            rows.append(dict(release=int(z),scores=d))
        out[m]=rows
    return out


def fit():
    p=seal();data,blocks,ids,stride=training()
    X,Y,g,span,late,before,active=data
    folds=np.array_split(np.random.default_rng(SEED+135).permutation(ids),3)
    scores={};support=[];trace=[]
    for val in folds:
        train=np.array([i for i in ids if i not in val])
        d,b=project_subset(data,blocks,train)
        z,c=project_subset(data,blocks,val)
        m,h=estimate(d[0],d[1],d[3],d[6],b)
        o,posterior=predict(m,z[0],z[1],c,z[6])
        for key,rr in measurements(o,z[1],z[2],z[4],z[5],z[6]).items():
            scores.setdefault(key,[]).extend(rr)
        # Sensor support, not action or reward: coverage calibrated on unobserved whole releases.
        pool=d[0][d[6]];r=np.random.default_rng(SEED+9)
        pool=pool[r.choice(len(pool),min(3700,len(pool)),replace=False)]/m["support_scale"]
        tree=cKDTree(pool)
        v=z[0][z[6]]/m["support_scale"]
        support.extend(tree.query(v,k=1,workers=1)[0].tolist())
        trace.append(dict(excluded=[int(x) for x in val],state_curve=h,confidence=float(np.median(posterior[z[6]]))))
        print("release exclusion",list(val),len(z[0]),flush=True)
    m,h=estimate(X,Y,span,active,blocks)
    r=np.random.default_rng(SEED+9)
    pool=X[active]
    sampled=pool[r.choice(len(pool),min(4800,len(pool)),replace=False)]/m["support_scale"]
    m.update(support=sampled,threshold=np.quantile(support,.96),stride=stride)
    np.savez_compressed(MODEL,**m)
    summary={k:{stage:dict(opposite=float(np.mean([r["scores"][stage]["opposite"]
                                 for r in rr if stage in r["scores"]])),
                                 rms=float(np.mean([r["scores"][stage]["rms"]
                                 for r in rr if stage in r["scores"]])),
                                 releases=sum(stage in r["scores"] for r in rr)) for stage in ("inward","last10","preceding")}
             for k,rr in scores.items()}
    f=dict(protocol=_hash(PLAN),model=_hash(MODEL),actual_clocks=len(X),releases=len(ids),
           score_defined_segments=len(blocks),held_release_diagnostics=summary,release_rows=scores,
           held_release_folds=trace,final=h,support_radius=float(m["threshold"]),
           oracle_only="Current true teacher action is used only to compute the best head offline.")
    _write(FIT,f);print("Fitted",summary,flush=True)


@lru_cache(maxsize=1)
def read():
    with np.load(MODEL) as z:m={k:z[k] for k in z.files}
    return m,cKDTree(m["support"])


class Router:
    def __init__(self,home,role):
        self.m,self.tree=read();self.role=role;self.sensor=State(home)
        self.p=self.m["start"];self.latched=None;self.latch_conf=0.;self.inbound=False
        self.count=0;self.stats={k:0 for k in ("clocks","issuer","fallback","unknown","transition","first_protected")}
        self.prev=None;self.rows=[]

    def reset_approach(self):
        self.p=self.m["start"];self.latched=None;self.latch_conf=0.;self.inbound=False;self.prev=None

    def issue(self,x,q,ref,stride,default,paid,rails):
        s=self.sensor.sample(x,q,ref,stride)
        self.stats["clocks"]+=1
        if x is not None and x[4]>.75:
            self.inbound=False;self.latched=None;self.latch_conf=0.;self.prev=None
        if x is not None and x[4]<-.9 and -1.54<x[1]<-.33:
            self.inbound=True
        if not paid:
            self.stats["first_protected"]+=1
            return default
        A=transform(s,self.m)[0]; evidence=A@self.m["gate"]
        self.p=posterior_step(self.p,self.m["matrix"],self.m["start"],.84*evidence)
        if not self.inbound or self.sensor.age>5 or (x is not None and x[1]<-1.62):
            return default
        k=int(np.argmax(self.p));c=float(np.max(self.p))
        if self.role=="latch":
            if self.latched is None:
                self.latched=k;self.latch_conf=c
            k=self.latched;c=self.latch_conf
        dist=float(self.tree.query(s/self.m["support_scale"],k=1)[0])
        if dist>self.m["threshold"] or c<.37:
            self.stats["unknown"]+=1
            return default
        low,high=rails
        predicted=np.clip(A@self.m["heads"][k],np.maximum(-.8,(low-ref)/stride),
                          np.minimum(.8,(high-ref)/stride))
        self.stats["issuer"]+=1
        self.stats["transition"]+=int(self.prev is not None and self.prev!=k);self.prev=k
        self.rows.append(dict(t=self.stats["clocks"]-1,slot=paid,mode=k,posterior=self.p.tolist(),
                              distance=dist,delta_max=float(np.max(abs(predicted-default)))))
        return predicted


def play_point(job):
    card,shot,role=job
    a,resources=source.motor.WORLD[0]
    if role=="incumbent":
        with patch.object(source,"far",opponent):
            r=source.run_one((card,shot,"direct"))
        return dict(id=card["id"],role=role,zone=card["exposure"],summary=r["summary"],
                    game=r["record"],application=None)
    ready=seal()["home"]
    base=source.motor.Actor
    router=Router(ready,role)
    paid=0;owed=False;first_paid=None
    exchange=a.exchange
    def public(ours,far):
        nonlocal paid,owed,first_paid
        result=exchange(ours,far)
        for e in result[-1]["events"]:
            if e["kind"]!="legal_return":continue
            if e["side"]==-1:owed=True
            elif owed:
                paid+=1;owed=False
                if first_paid is None:first_paid=router.stats["clocks"]
                router.reset_approach()
        return result
    class Motor(base):
        def command(self,x,q,ref,stride,lo,hi):
            u,k,p=super().command(x,q,ref,stride,lo,hi)
            if self.field is not None:
                u=router.issue(x,q,ref,stride,u,paid,(lo,hi))
                self.rows[-1][-1]=u.tolist()
            return u,k,p
    began=process_time()
    with patch.object(source,"far",opponent),patch.object(a,"exchange",public),patch.object(source.motor,"Actor",Motor):
        v=source.run_one((card,shot,"direct"))
    return dict(id=card["id"],role=role,zone=card["exposure"],summary=v["summary"],game=v["record"],
                application=dict(cpu_s=process_time()-began,first_paid_control=first_paid,**router.stats,decisions=router.rows))


def worker(cores,role):
    source.worker(cores,"direct")
    if role!="incumbent":
        _,res=source.motor.WORLD[0]
        if not np.array_equal(read()[0]["stride"],res[2]):
            raise ValueError("Native rail increments no longer match the actual source commands")


def episodes(stage,role,cores):
    p=seal();out=ROOT/stage/role;out.mkdir(exist_ok=True,parents=True)
    pin=dict(plan=_hash(PLAN),model=_hash(MODEL) if role!="incumbent" else None)
    cards=p[stage];pending=[]
    for c in cards:
        path=out/f"{c['id']}.json.gz"
        if path.exists():
            z=_read(path)
            if z["pin"]!=pin or z["id"]!=c["id"] or z["role"]!=role:
                raise ValueError("Changed native assessment")
        else:pending.append((c,p["shots"][str(c["id"])],role))
    if not pending:return
    with get_context("spawn").Pool(len(cores),initializer=worker,initargs=(cores,role)) as pool:
        for r in pool.imap_unordered(play_point,pending,chunksize=1):
            _write(out/f"{r['id']}.json.gz",dict(r,pin=pin));print(stage,role,r["id"],r["summary"]["legal"],
                         r["summary"]["opening"],None if r["application"] is None else r["application"]["issuer"],flush=True)


def compare(stage):
    from statistics import median
    p=seal()
    experiments={r:[_read(ROOT/stage/r/f"{c['id']}.json.gz") for c in p[stage]] for r in ROLES}
    total={};pair=[]
    for role,rr in experiments.items():
        v=[r["summary"] for r in rr]
        total[role]=dict(legal=sum(x["legal"] for x in v),powered=sum(x["powered"] for x in v),
                         median=median(x["legal"] for x in v),absent=sum(not x["eligible_opening"] for x in v),
                         playable_faults=sum(x["opening"]==0 for x in v),n_games=len(v),
                         at_least_five=sum(x["legal"]>=5 for x in v),winner=sum(x["point_winning_returns"] for x in v),
                         depth=max(x["legal"] for x in v),
                         matches_issuer=sum(r["application"]["issuer"] for r in rr if r["application"] is not None),
                         approached_points=sum(r["application"] is not None and r["application"]["issuer"]>0 for r in rr),
                         switches=sum(r["application"]["transition"] for r in rr if r["application"] is not None))
    for notes in zip(*(experiments[r] for r in ROLES),strict=True):
        a,b,c=notes;rg=[]
        for x in (b,c):
            base=a["game"];current=x["game"];q=x["application"]["first_paid_control"]
            if q is None:q=len(current["actions"])
            f=alignment.same_feed(base,current)
            n=base["actions"][:q]==current["actions"][:q]
            real=[dict(offer=r["offer"],incumbent=r["direct"],candidate=r["teacher"],
                       powered=r["powered"],wins=r["wins"]) for r in source.course_attrib(base,current)]
            rg.append(dict(first_aligned=f,exact_receipt_changes=real,incumbent_signed_first_prefix=n,
                           later_moves=x["application"]["issuer"],legal=x["summary"]["legal"],
                           powered=x["summary"]["powered"],opening=x["summary"]["opening"],
                           official_terminal=x["summary"]["terminal"]))
        pair.append(dict(id=a["id"],zone=a["zone"],incumbent=a["summary"],latch=rg[0],switch=rg[1]))
    by_width={k:{w:dict(legal=sum(r["summary"]["legal"] for r in rr if r["zone"]==w),
                            median=median(r["summary"]["legal"] for r in rr if r["zone"]==w))
                 for w in ("compact","lateral") if any(r["zone"]==w for r in rr)}
              for k,rr in experiments.items()}
    return dict(total=total,pair=pair,by_width=by_width)


def report():
    f=_read(FIT);a=compare("assessment");b=compare("retention")
    z=dict(offline=f["held_release_diagnostics"],assessment=a,retention=b,method="Frozen complete native points only. Not an official continuous streak.")
    _write(ROOT/"results.json",z); print("TT486",a["total"],"retention",b["total"],flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal","fit","assessment","retention","report"))
    cli.add_argument("--cores",nargs="+",type=int,default=[1]);cli.add_argument("--role",choices=ROLES,default="switch")
    a=cli.parse_args()
    if a.stage=="seal":
        p=seal();print("Sealed",[(x["id"],x["exposure"]) for x in p["assessment"]],flush=True)
    elif a.stage=="fit":fit()
    elif a.stage=="report":report()
    else:episodes(a.stage,a.role,a.cores)
