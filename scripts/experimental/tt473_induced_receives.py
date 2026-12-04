"""Practice on the actual second ball induced by continuously varying a paid opening."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt471_online_body_examples as first
from . import tt461_next_return as earned
from . import tt470_feedback_search as past
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT=Path("artifacts/tt473_induced_receives")
PLAN=ROOT/"protocol.json"
MODEL=ROOT/"model.json"
SOURCE=first.bank.ROOT
M=first.M
ROLE=first.match
SEED=4731203
SPECIAL=(3079,6979,13016,10043)
BASIS_NAMES=(3,4)
WIDTHS=("compact","lateral")
MAX_CHANGE=.44
POSE=None
ACTOR=M.Actor


def enroll():
    if PLAN.exists():
        return _read(PLAN)
    ROOT.mkdir(exist_ok=True)
    first.initialize()
    deck=_read(first.bank.PLAN)
    old_cards={c["id"]:c for c in deck["assessment"]}
    rng=np.random.default_rng(SEED)
    training=[]
    for i,a in zip(SPECIAL,(.30,.80,.22,.73),strict=True):
        training.append(dict(card=old_cards[i],alpha=a,source="TT471 affected development"))
    # Extra training origins are chosen by existence of a real second delivery
    # to TT458, not by whether it could subsequently pay or fail.
    collection=[]
    for c in deck["assessment"][24:]:
        r=_read(SOURCE/"candidate"/f"{c['index']:03d}.json.gz")
        if len(r["point"]["placements"]["delivered"])>=2:
            collection.append(c)
    per={w:[c for c in collection if c["exposure"]==w] for w in WIDTHS}
    for w in WIDTHS:
        ids=rng.choice(len(per[w]),3,replace=False)
        for j,index in enumerate(ids):
            a=float(rng.uniform(.15,.36) if j%2 else rng.uniform(.63,.83))
            training.append(dict(card=per[w][int(index)],alpha=a,source="TT464 real opening delivery"))
    used_training={r["card"]["id"] for r in training}
    scores=sorted((c for c in collection if c["id"] not in used_training),
                  key=lambda c:-_read(SOURCE/"candidate"/f"{c['index']:03d}.json.gz")["legal"])
    controls=[dict(card=c,alpha=0.,source="original long point") for c in scores[:4]]
    pool,raw=ROLE.measured()
    _,_,seen,deny,bounds,_=pool.reference.candidate_pool()
    ms=set(M.G.manifests(before=473))
    for d in ROOT.parent.glob("tt4[34567][0-9]_*"):
        if d==ROOT:continue
        for pattern in ("*plan.json","*starts.json","**/protocol.json","streak-*.json.gz","witness.json.gz"):
            ms.update(d.glob(pattern))
    for f in sorted(ms):
        for v in M.G.fresh.records(_read(f)):
            i=v.get("id",v.get("release"))
            if isinstance(i,int):deny.add(i)
            seen.update(v[k] for k in ("seed","reply_seed") if isinstance(v.get(k),int))
    def fp(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    old={fp(i) for i in deny if i in raw}
    def seed():
        while (u:=int(rng.integers(1,2**30))) in seen:pass
        seen.add(u);return u
    values=sorted(pool.eligible(raw,deny,bounds));rng.shuffle(values)
    held=[]
    for i in values:
        h=fp(i)
        if h in old:continue
        old.add(h);j=len(held)
        w=WIDTHS[j%2]
        card=dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",exposure=w,reply_seed=seed())
        # Neither interval was used in acquired mixtures; no post-outcome selection.
        a=float(rng.uniform(.46,.58) if j%4<2 else rng.uniform(.86,.97))
        held.append(dict(card=card,alpha=a,source="novel measured launch / held mixture"))
        if len(held)==12:break
    assert len(held)==12
    shots={str(z["card"]["id"]):pool.rotate(raw[z["card"]["id"]]) for z in held}
    shots.update({str(z["card"]["id"]):deck["shots"][str(z["card"]["id"])] for z in training+controls})
    paid=_read(earned.MODEL)
    directions=np.asarray(paid["directions"])[list(BASIS_NAMES)]
    d=directions/np.linalg.norm(directions,axis=1)[:,None]
    basis=MAX_CHANGE*d
    signs=[list(x) for x in ((1,0),(-1,0),(0,1),(0,-1))]
    for r in training:
        r["order"]=[signs[int(j)] for j in rng.permutation(len(signs))]
    inputs=(Path(__file__),Path(first.__file__),Path(first.opponent.__file__),first.PRIOR,first.PLAN,
            first.bank.PLAN,first.body.optical.MAP,earned.MODEL,ROLE.checkpoint("carried"),M.continued.ENTRY,M.T.b.BASE,
            past.PLAN)
    p=dict(training=training,held=held,controls=controls,shots=shots,basis=basis.tolist(),seed=SEED,
           pins={str(f):_hash(f) for f in inputs},
           scope="TT463 physical opponent, fixed TT458 participant with a smooth experimental interpolation of TT471's "
                 "public first-receive delta. Nothing modifies the first action between second-control arms. "
                 "On training starts record every natural offer. Probe up to four signed movement directions on "
                 "each missed second receive, stopping once one is physically earned; use paid second cues and "
                 "a single preassigned signed challenge to bound overlap with already competent moves. "
                 "Fit one continuous local rate correction, not replay or an action menu. Test frozen on all "
                 "12 fresh starts at unseen opening mixtures; old longest points remain separate.",
           context="Current second stereo position and rates and encoder/reference lag. The correction is not given "
                   "initial action mixture, arm-payment history beyond the ordinal public play boundary, native "
                   "ball or blade pose, launch IDs, geometry targets or a guessed opponent reply.")
    _write(PLAN,p);return p


def context(x,q,ref,past):
    return np.r_[x[0]/.26,(x[1]+.62)/.32,(x[2]-1.02)/.17,x[3]/1.4,(x[4]+3.9)/1.5,x[5]/1.7,
                 (q[0]+.04)/.55,(ref[3]-q[3])/.13,(q[3]-past[3])/.057]


def clip(u,du,ref,stride,lo,hi):
    elo=np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5])
    ehi=np.minimum(.8,(hi[:5]-ref[:5])/stride[:5])
    a=u.copy();a[:5]=np.clip(u[:5]+du,elo,ehi)
    return a


def rollout(assignment,shot,basis,opening,policy):
    c=assignment["card"];alpha=assignment["alpha"]
    stepper=first.Receive(lambda *_:None)
    trace=dict(onset=None,first=[],second=[])
    ready=[]
    class Active(ACTOR):
        def begin(self):
            super().begin();self.qs=deque(maxlen=3);self.tag=None;self.coef=None
        def command(self,x,q,ref,stride,lo,hi):
            prev=self.prev_q
            u,k,p=super().command(x,q,ref,stride,lo,hi)
            if self.field is None:
                return u,k,p
            self.qs.append(q[:5].copy())
            du=None
            if stepper.index==1 and first.eligible(x) and len(self.qs)==3 and alpha:
                now,older=POSE.predict([self.qs[-1],self.qs[0]])
                z=first.signal(x,now,older)
                raw=opening.correction(z)*float(M.gate(x[1]))
                permitted=clip(u,raw,ref,stride,lo,hi)[:5]-u[:5]
                # Mix the bounded actual TT471 intervention with the unchanged
                # action. Alpha zero/one preserve its exact invocation endpoints.
                if np.max(abs(permitted))>.018:
                    du=alpha*permitted
                label="first"
            if stepper.index==2 and x is not None and prev is not None and x[4]<-1.15 and -1.72<x[1]<-.58:
                if self.tag is None:
                    self.tag=self.t
                    z=context(np.asarray(x),q,ref,prev)
                    self.coef=np.asarray(policy(z))
                    trace["onset"]=dict(tick=self.t,key=z.tolist(),coef=self.coef.tolist())
                age=self.t-self.tag
                if age<14:
                    # Coefficients act through measured, live approach and not
                    # a sequence of saved motor states. Enter, act, release.
                    g=float(np.clip((-.55-x[1])/.29,0.,1.)*np.clip((x[1]+1.73)/.22,0.,1.))
                    du=g*(self.coef@basis)
                    label="second"
            if du is not None and np.any(du):
                v=clip(u,du,ref,stride,lo,hi)
                if np.max(abs(v-u))>1.e-10:
                    trace[label].append([self.t,(v-u)[:5].tolist()])
                    u=v
            return u,k,p
    world=M.WORLD[0];original=world[0].exchange
    def count(*a,**k):
        st=original(*a,**k);stepper.events(st[-1]["events"]);return st
    start=process_time()
    with patch.object(M,"Actor",Active),patch.object(world[0],"exchange",count),first.opponent.enabled(ready):
        row=ROLE.play_one(world,c,shot,"carried",0)
    return dict(id=c["id"],alpha=alpha,point=row,trace=trace,cpu_s=process_time()-start)


def zero(_):
    return np.zeros(2)


def receipts(row):
    return rally_outcomes(row["point"]["events"])


def legal_second(row):
    p=receipts(row)
    return float(p[1]["legal"]) if len(p)>1 else 0.


def fingerprint(row,idx):
    pt=row["point"];d=pt["placements"]["delivered"]
    return past.baseline.prior.arrival(pt["events"],d[idx]) if len(d)>idx else None


def through_opening(a,b):
    def before(row):
        e=row["point"]["events"];offered=False
        for i,z in enumerate(e):
            if z["kind"]=="legal_return":
                if z["side"]==-1:offered=True
                elif offered:
                    ticks=int(np.ceil(z["time"]/M.MP.DT-1e-6))
                    return row["point"]["actions"][:ticks],e[:i+1]
        return row["point"]["actions"],e
    assert digest_json(before(a))==digest_json(before(b))
    assert a["trace"]["first"]==b["trace"]["first"]


def compare(a,b):
    assert (a["id"],a["alpha"])==(b["id"],b["alpha"])
    through_opening(a,b)
    first_a,first_b=[fingerprint(r,0) for r in (a,b)]
    assert first_a==first_b
    cut_a,cut_b=[r["trace"]["onset"] for r in (a,b)]
    if cut_a is not None or cut_b is not None:
        assert cut_a is not None and cut_b is not None
        assert (cut_a["tick"],cut_a["key"])==(cut_b["tick"],cut_b["key"])
        assert a["point"]["actions"][:cut_a["tick"]]==b["point"]["actions"][:cut_b["tick"]]
    oa,ob=[fingerprint(r,1) for r in (a,b)]
    # Actual advances can censor a ball. Keep the point and denominator, but
    # do not call a changed path an exact same-flight legal rescue.
    return dict(exact_second=oa==ob and oa is not None,
                base_delivered=oa is not None, learned_delivered=ob is not None,
                before=legal_second(a),after=legal_second(b),
                base_total=a["point"]["closing_count"],new_total=b["point"]["closing_count"])


def acquire(p,opening):
    path=ROOT/"practice.json.gz";d=_read(path) if path.exists() else dict(protocol=_hash(PLAN),rows=[])
    assert d["protocol"]==_hash(PLAN)
    n=len(d["rows"]);basis=np.asarray(p["basis"])
    for t in p["training"][n:]:
        c=t["card"];s=p["shots"][str(c["id"])]
        a=rollout(t,s,basis,opening,zero)
        paid=legal_second(a)
        data=dict(assignment=t,baseline=a,trials=[],target=[0.,0.],level="no-receive")
        if fingerprint(a,1) is not None and a["trace"]["onset"] is not None:
            count=1 if paid else len(t["order"])
            data["level"]="paid-protect" if paid else "miss"
            for co in t["order"][:count]:
                b=rollout(t,s,basis,opening,lambda _:co)
                q=compare(a,b)
                data["trials"].append(dict(variation=co,played=b,compare=q))
                if not paid and q["exact_second"] and q["after"]:
                    data.update(target=co,level="learned")
                    break
        d["rows"].append(data);_write(path,d)
        print("TT473 practice",c["id"],data["level"],len(data["trials"]),a["point"]["closing_count"],
              [q["compare"]["new_total"] for q in data["trials"]],flush=True)
    return d


class Field:
    def __init__(self,data):
        self.x=np.asarray([z["key"] for z in data["samples"]])
        self.y=np.asarray([z["theta"] for z in data["samples"]])
        self.paid=np.asarray([z["protected"] for z in data["samples"]])
        self.good=np.linalg.norm(self.y,axis=1)>0.

    def __call__(self,k):
        if not np.any(self.good):
            return np.zeros(2)
        d=np.sqrt(np.mean((self.x-k)**2,axis=1))
        if min(d[self.good])>.88:
            return np.zeros(2)
        if np.any(self.paid) and min(d[self.paid])<=.76*min(d[self.good])+.045:
            return np.zeros(2)
        w=np.exp(-3.1*d*d)
        # Weighted grown motor coefficients. This does not return a stored action
        # or emit a candidate menu; unearned and already paid experience shrink it.
        a=w@self.y/(w.sum()+.16)
        return np.clip(a,-.86,.86)


def fit(p,train):
    rows=[]
    for r in train["rows"]:
        a=r["baseline"];c=a["trace"]["onset"]
        if c is None or fingerprint(a,1) is None:continue
        rows.append(dict(source=a["id"],key=c["key"],theta=r["target"],protected=bool(legal_second(a)),
                         changed_first=bool(a["trace"]["first"])))
    m=dict(protocol=_hash(PLAN),practice=_hash(ROOT/"practice.json.gz"),samples=rows,
           learned=sum(np.any(x["theta"]) for x in rows))
    _write(MODEL,m);return m


def assess(p,opening,model):
    if not model["learned"]:
        print("TT473 stopped before held: no new learned actions",flush=True);return
    field=Field(model)
    for name in ("held","controls"):
        f=ROOT/(name+".json.gz")
        data=_read(f) if f.exists() else dict(model=_hash(MODEL),rows=[])
        assert data["model"]==_hash(MODEL)
        for t in p[name][len(data["rows"]):]:
            c=t["card"];s=p["shots"][str(c["id"])]
            a=rollout(t,s,p["basis"],opening,zero)
            b=rollout(t,s,p["basis"],opening,field)
            q=compare(a,b)
            data["rows"].append(dict(assignment=t,before=a,after=b,comparison=q));_write(f,data)
            print("TT473",name,c["id"],q,len(b["trace"]["second"]),flush=True)


def main():
    global POSE
    pa=ArgumentParser(description=__doc__)
    pa.add_argument("stage",choices=("seal","train","assess","all"))
    pa.add_argument("--core",type=int,default=2)
    a=pa.parse_args();p=enroll()
    if a.stage=="seal":return
    assert all(_hash(Path(f))==h for f,h in p["pins"].items())
    POSE=first.body.map_board()
    prior=_read(first.PRIOR);mem=first.Memory(prior["rows"],prior["inverse"])
    M.worker([a.core])
    if a.stage in ("train","all") and not MODEL.exists():
        fit(p,acquire(p,mem))
    if a.stage in ("assess","all"):
        assess(p,mem,_read(MODEL))


if __name__=="__main__":
    main()
