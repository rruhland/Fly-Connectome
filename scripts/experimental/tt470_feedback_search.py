"""Fit one smooth direct feedback residual from matched, complete table-tennis games."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt458_earned_policy as baseline
from . import tt395_optical_board as optical
from . import tt462_streak_match as old
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt470_feedback_search")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"model.json"
SEED = 4701203
WAVES, DIRECTIONS, BATCH = 2, 5, 4
SIGMA, STEP, MAX_RATE = .18,.071,.29
SHAPE = (5,4)
WIDTHS = ("compact","lateral")
m = old.motor
BODY = None
ACTOR = m.Actor


def enroll():
    if PLAN.exists():
        return _read(PLAN)
    ROOT.mkdir(exist_ok=True)
    pool,raw = old.measured()
    _,_,seeds,denied,limits,_ = pool.reference.candidate_pool()
    docs=set(m.G.manifests(before=470))
    for folder in ROOT.parent.glob("tt4[34567][0-9]_*"):
        if folder!=ROOT:
            for glob in ("*plan.json","*starts.json","**/protocol.json","streak-*.json.gz","witness.json.gz"):
                docs.update(folder.glob(glob))
    for path in sorted(docs):
        for r in m.G.fresh.records(_read(path)):
            i=r.get("id",r.get("release"))
            if isinstance(i,int):
                denied.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fp(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen={fp(i) for i in denied if i in raw}
    rng=np.random.default_rng(SEED)
    choices=sorted(pool.eligible(raw,denied,limits));rng.shuffle(choices)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(s);return s
    buckets={(w,s):[] for w in WIDTHS for s in (-1,1)}
    assignments=[]
    for i in choices:
        h=fp(i)
        if h in seen:
            continue
        w=WIDTHS[len(assignments)%2]
        c=dict(pool.card(i,"full",0,seed()),opening="random",profile="reach",exposure=w,reply_seed=seed())
        target=m.draw(c,0)[0]
        key=w,1 if target>=0. else -1
        if len(buckets[key])<14:
            c["id"]=i
            buckets[key].append(c);assignments.append(i);seen.add(h)
        if all(len(v)>=14 for v in buckets.values()):
            break
    if not all(len(v)>=14 for v in buckets.values()):
        raise ValueError("Not enough preassigned distinct releases")
    def take(n):
        cards=[]
        for j in range(n):
            for z in buckets.values():
                cards.append(z.pop(0))
        rng.shuffle(cards)
        return [dict(c,index=j) for j,c in enumerate(cards)]
    practice=[take(2) for _ in range(WAVES)]
    validate=take(2)
    held=take(4)
    # Independent natural TT458 positives used solely for retention assessment.
    ref=baseline.roster()
    refrows={r["id"]:r for r in _read(baseline.ROOT/"fresh-games.json.gz")["rows"]}
    retained=[c for c in ref["assessment"] if refrows[c["id"]]["after"]["grade"]["opening"]==1.][:6]
    assert len(retained)==6
    shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in sum(practice,[])+validate+held}
    shots.update({str(c["id"]):ref["shots"][str(c["id"])] for c in retained})
    ds=[]
    for _ in range(WAVES):
        z=rng.normal(size=(np.prod(SHAPE),DIRECTIONS))
        directions=np.linalg.qr(z)[0].T*np.sqrt(np.prod(SHAPE))
        ds.append(directions.reshape(DIRECTIONS,*SHAPE).tolist())
    fixed=(Path(__file__),Path(m.__file__),Path(m.T.__file__),baseline.lesson.MODEL,m.continued.ENTRY,
           m.T.b.BASE,m.FIELD,m.ACTUAL,m.G.FEEDS,optical.MAP,baseline.ROOT/"fresh-games.json.gz",
           *(Path(d.__file__) for d in (baseline,old)))
    p=dict(practice=practice,development=validate,held=held,retention=retained,shots=shots,
           directions=ds,sigma=SIGMA,step=STEP,max_rate=MAX_RATE,
           pins={str(f):_hash(f) for f in fixed},
           training="Two complete-game optimization waves; 5 orthogonal antithetic directions and 4 shared launches "
                    "per direction (two widths, both requested sides). Four different card pairs; waves fresh. "
                    "All score trials are real, no rollout estimates. Admission into next generation and selection "
                    "of one nonzero endpoint use separate development only.",
           objective="min(5,official legal near returns) + .22 paid opening + .07 exp(-.11 m-scaled "
                     "camera/body-map separation) when an actual final miss has optical support. "
                     "Retention and held official reports use no shaped-score additions.")
    _write(PLAN,p);return p


def features(x,q,past,ref,nominal):
    if x is None or past is None or x[4]>=-1.15:
        return None,0.
    y=x[1]
    envelope=float(np.clip((.96-y)/.36,0,1)*np.clip((y+1.98)/.34,0,1))
    if not envelope:
        return None,0.
    late=float(np.clip((-y-.65)/.67,0,1))
    lateral=np.tanh(x[0]/.31+.34*x[3]/1.20)
    lag=np.tanh((ref[:5]-q[:5])/.11)
    achieved=np.tanh((q[:5]-past[:5])/.044)
    vertical=np.tanh(x[5]/1.65)
    # Motion-rate gain, lag/velocity impedance, lateral flow (earlier),
    # and vertical approach (later); all are causal continuous features.
    return np.column_stack((nominal[:5],.62*achieved-lag,np.full(5,lateral*(1-.60*late)),
                            np.full(5,vertical*late))),envelope


def direct(beta,x,q,past,ref,nominal,stride,lo,hi):
    phi,env=features(x,q,past,ref,nominal)
    if phi is None:
        return nominal
    raw=env*np.clip(np.sum(beta*phi,axis=1),-MAX_RATE,MAX_RATE)
    before=nominal[:5]
    if not np.any(raw):
        return nominal
    reach_lo=np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5])
    reach_hi=np.minimum(.8,(hi[:5]-ref[:5])/stride[:5])
    u=nominal.copy();u[:5]=np.clip(before+raw,reach_lo,reach_hi)
    return u


def play(c,s,params,checkpoint):
    arr=np.asarray(params)
    actors=[]
    class Residual(ACTOR):
        def __init__(self,w,field):
            super().__init__(w,field)
            self.active=not actors and bool(np.any(arr))
            self.actions_changed=[]
            actors.append(self)
        def command(self,x,q,ref,stride,lo,hi):
            past=self.prev_q
            u,k,p=super().command(x,q,ref,stride,lo,hi)
            if self.active:
                v=direct(arr,x,q,past,ref,u,stride,lo,hi)
                d=v[:5]-u[:5]
                if np.max(abs(d))>1.e-10:
                    self.actions_changed.append([self.t,d.tolist()])
                u=v
                self.rows[-1][-1]=u.tolist()
            return u,k,p
    with patch.object(m,"Actor",Residual):
        r=m.play(m.WORLD[0],c,s,"proposal",baseline.Player(checkpoint))
    r["residual"]=actors[0].actions_changed
    assert all(a==v[-1] for a,v in zip(r["actions"],r["public"],strict=True))
    return r


def score(r):
    grade=baseline.prior.grade(r)
    events=r["events"];first=rally_outcomes(events)
    dense=0.;gap=None
    if first and not first[-1]["legal"]:
        # Official far scoring only delimits the just-completed public receive.
        # Distance itself is entirely camera plus encoder calibration, never a
        # true ball/contact position, witness, simulated candidate, or CAD.
        after=max(e["time"] for e in events if e["kind"]=="legal_return" and e["side"]==-1)
        xs=[(z[1],z[2]) for z in r["public"] if z[1] is not None and z[0]/60>=after
            and -1.87<z[1][1]<-1.13 and z[1][4]<-1.15]
        if xs:
            x,q=map(np.asarray,zip(*xs,strict=True))
            gap=float(np.linalg.norm(x[:,:3]-BODY.predict(q)[:,:3],axis=1).min())
            dense=.07*np.exp(-gap/.11)
    return dict(**grade,shaping=float(dense),optical_gap_m=gap,
                reward=float(min(5,grade["own"])+.22*(grade["opening"]==1.)+dense),
                active_ticks=len(r["residual"]),terminal=baseline.prior.native_point(events))


def play_batch(p,tag,cards,params,checkpoint):
    path=ROOT/(tag+".json.gz")
    info=dict(plan=_hash(PLAN),params=np.asarray(params).tolist(),tag=tag)
    data=_read(path) if path.exists() else dict(**info,rows=[])
    assert all(data[k]==v for k,v in info.items())
    n=len(data["rows"])
    assert [r["id"] for r in data["rows"]]==[c["id"] for c in cards[:n]]
    for c in cards[n:]:
        t=process_time();r=play(c,p["shots"][str(c["id"])],params,checkpoint)
        s=score(r)
        data["rows"].append(dict(id=c["id"],point=r,score=s,cpu_s=process_time()-t))
        _write(path,data)
        print(tag,len(data["rows"]),c["id"],s["own"],s["active_ticks"],flush=True)
    return data["rows"]


def order(rows):
    # For candidate admission prefer greater legal performance, then give
    # independent first-pay and less variance priority over any dense tie break.
    return (sum(min(5,x["score"]["own"]) for x in rows),sum(x["score"]["opening"]==1. for x in rows),
            -sum(x["score"]["own"]==0 for x in rows),sum(x["score"]["reward"] for x in rows))


def train(p,checkpoint):
    center=np.zeros(SHAPE);start=play_batch(p,"development-zero",p["development"],center,checkpoint)
    best_score=order(start); candidates=[]
    for wave in range(WAVES):
        deck=p["practice"][wave]
        # Each sign pair sees the same assigned varied set. Rotate within the
        # two-width blocks to prevent any one trajectory driving all directions.
        groups={(w,1 if m.draw(c,0)[0]>=0 else -1):[] for w in WIDTHS for c in deck}
        for c in deck:
            groups[(c["exposure"],1 if m.draw(c,0)[0]>=0 else -1)].append(c)
        delta=[]
        directions=np.asarray(p["directions"][wave])
        if not all(len(v)==2 for v in groups.values()):
            raise ValueError("Training lost its fixed lane assignment")
        for j,b in enumerate(directions):
            cards=[g[(j+k+wave)%2] for k,g in enumerate(groups.values())]
            res=[]
            for role,sign in (("plus",1),("minus",-1)):
                res.append(play_batch(p,f"wave{wave}-d{j}-{role}",cards,center+sign*SIGMA*b,checkpoint))
            delta.append(float(np.mean([a["score"]["reward"]-z["score"]["reward"]
                                    for a,z in zip(*res,strict=True)])))
        tangent=np.einsum("n,nij->ij",delta,directions)/len(directions)
        max_entry=max(.12,float(np.max(abs(tangent))))
        candidate=np.clip(center+STEP*tangent/max_entry,-.24,.24)
        dev=play_batch(p,f"development-{wave}",p["development"],candidate,checkpoint)
        grade=order(dev)
        candidates.append(dict(wave=wave,contrasts=delta,theta=candidate.tolist(),development=list(grade),
                          proposed_from=center.tolist(),admitted=grade>=best_score))
        if grade>=best_score:
            center=candidate;best_score=grade
        print("wave",wave,"paired",np.round(delta,4).tolist(),"dev",grade,"accepted",grade>=best_score,flush=True)
    valid=[d for d in candidates if np.any(d["theta"])]
    if not valid:
        raise ValueError("All training feedback contrasts were completely null")
    win=max(valid,key=lambda d:tuple(d["development"]))
    _write(MODEL,dict(plan=_hash(PLAN),theta=win["theta"],wave=win["wave"],training=candidates,
                      zero_development=list(order(start)),fitted_before_held=True))


def assess(p,checkpoint):
    book=_read(MODEL);assert book["plan"]==_hash(PLAN)
    play_batch(p,"held-entry",p["held"],np.zeros(SHAPE),checkpoint)
    play_batch(p,"held-learned",p["held"],book["theta"],checkpoint)
    play_batch(p,"retention-learned",p["retention"],book["theta"],checkpoint)


def main():
    global BODY
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","train","assess","all"))
    p.add_argument("--core",type=int,default=2)
    a=p.parse_args();plan=enroll()
    if a.stage=="seal":
        return
    assert all(_hash(Path(f))==h for f,h in plan["pins"].items())
    BODY=optical.BodyMap()
    m.worker([a.core])
    chk=_read(baseline.lesson.MODEL)
    if a.stage in ("train","all") and not MODEL.exists():
        train(plan,chk)
    if a.stage in ("assess","all"):
        assess(plan,chk)


if __name__=="__main__":
    main()
