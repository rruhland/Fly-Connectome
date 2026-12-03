"""Learn how an issued correction shifts the ball's observed location across the paddle face."""
from argparse import ArgumentParser
from multiprocessing import Value
from pathlib import Path

import numpy as np

from . import tt395_optical_board as board
from . import tt437_terminal_learning as base, tt438_ninth_ball_family as family
from . import tt395_relative_policy as surface
from . import tt440_shared_prefix as paired
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt445_optical_footprint")
STANCE = Path("artifacts/tt439_branchless_revision")
RECEIVES = Path("artifacts/tt441_independent_receives")
game = base.course
SOURCES = [STANCE/f"{role}-frozen.json.gz" for role in ("practice","held")]
MENU = family.prior_observations()[0]
MAPPING = None


def mapper():
    global MAPPING
    if MAPPING is None:
        MAPPING = board.BodyMap()
    return MAPPING


def footprint(frames, cue, end):
    # Minimum 3D separation along the observed incoming relative path, with
    # tangent-plane coordinates at each sample. No native collision time required.
    usable = [(t,x,q) for t,x,q,*_ in frames if cue<=t<min(end,cue+42)
              and x is not None and x[1]<-1.05 and x[4]<-.6]
    if len(usable)<2:
        return None
    ticks, positions, joints = zip(*usable,strict=True)
    blade = mapper().predict(joints)
    normal = blade[:,3:] * np.where(blade[:,4:5]<0,-1,1)
    relative = np.asarray(positions)[:,:3]-blade[:,:3]
    where = np.einsum("ijk,ik->ij",surface.tangent(normal),relative)
    direction = np.diff(where,axis=0)
    along = np.clip(-np.sum(where[:-1]*direction,axis=1)/np.maximum(1e-12,np.sum(direction**2,axis=1)),0,1)
    candidates = where[:-1]+along[:,None]*direction
    valid = np.diff(ticks)<=3
    if not valid.any():
        return None
    return candidates[np.argmin(np.where(valid,np.linalg.norm(candidates,axis=1),np.inf)),:2]


def cue_key(x,q,ref,previous):
    q = np.asarray(q)
    previous = q if previous is None else np.asarray(previous)
    x = np.asarray(x)
    poses = mapper().predict(np.array([q,previous]))
    n = poses[0,3:] * (1 if poses[0,4]>=0 else -1)
    axes = surface.tangent(n)[0]
    rel = axes@(x[:3]-poses[0,:3])
    rate = axes@(x[3:]-(poses[0,:3]-poses[1,:3])*60)
    return np.r_[base.local.key(x,q,ref,previous),rel,rate,n[:1],n[2:]]


def examples(frames,delivered,raw):
    result=[]
    for i,p in enumerate(delivered):
        t0=p["far_contact"]["time"]*60
        end=delivered[i+1]["far_contact"]["time"]*60 if i+1<len(delivered) else len(frames)+frames[0][0]
        hit=next((v for v in frames if t0<v[0]<min(end,t0+72) and game.old.can_latch(v[1])),None)
        if hit is None:
            continue
        t,x,q,ref,*_=hit
        out=footprint(frames,t,end)
        if out is None:
            continue
        old=next((v[2] for v in frames if v[0]==t-1),q)
        contact=p["near_contact"]
        radius=None if contact is None else float(np.linalg.norm(np.asarray(contact["location"])-contact["racket"]))
        result.append(dict(release=raw,leg=p["leg"],key=cue_key(x,q,ref,old).tolist(),
                           offset=out.tolist(),paid=bool(p["near_landed"]),native_radius_audit_only=radius))
    return result


def as_frames(sensor):
    return [[s["tick"],s["camera"],s["q"],s["ref"]] for s in sensor]


def corpus():
    nominal=[]
    for source in SOURCES:
        for r in _read(source)["rows"]:
            nominal.extend(examples(r["public"],r["placements"]["delivered"],r["id"]))
    pairs=[]
    for row in _read(RECEIVES/"practice.json.gz")["rows"]:
        original=row["baseline"]
        baseline=examples(original["controls"],original["placements"]["delivered"],original["id"])
        nominal.extend(baseline)
        for case in row["receipts"]:
            orig=next((z for z in baseline if z["leg"]==case["leg"]),None)
            if orig is None:
                continue
            for option,alt in case["alternatives"].items():
                frames=as_frames(alt["sensor"])
                out=footprint(frames,case["tick"],case["tick"]+42)
                if out is not None:
                    pairs.append(dict(release=original["id"],key=orig["key"],delta=MENU[int(option)][[0,2]].tolist(),
                                      change=(out-orig["offset"]).tolist(),paid=alt["paid"]))
    for row in _read(family.ROOT/"practice.json.gz")["rows"]:
        branches=row["branches"]
        if not branches:continue
        original=next(v for v in branches if v["action"]==0)
        f=as_frames(original["sensor"])
        t,x,q,ref=f[0]; prior=row["scout"]["controls"]
        previous=next((z["q"] for z in prior if z["tick"]==t-1),q)
        key=cue_key(x,q,ref,previous).tolist()
        start=footprint(f,t,t+42)
        if start is None:continue
        for alt in branches:
            if not alt["action"]:continue
            out=footprint(as_frames(alt["sensor"]),t,t+42)
            if out is not None:
                pairs.append(dict(release=15386,key=key,delta=MENU[alt["action"]][[0,2]].tolist(),
                                  change=(out-start).tolist(),paid=alt["paid"]))
    return nominal,pairs


class FootprintModel:
    def __init__(self,nominal,pairs):
        x=np.array([r["key"] for r in nominal])
        self.center=x.mean(0)
        self.scale=np.maximum(x.std(0),.05)
        self.x=(x-self.center)/self.scale
        self.y=np.array([r["offset"] for r in nominal])
        self.paid=np.array([r["paid"] for r in nominal])
        self.tx=(np.array([r["key"] for r in pairs])-self.center)/self.scale
        self.actions=np.array([r["delta"] for r in pairs])
        self.shift=np.array([r["change"] for r in pairs])
        self.ids=np.array([r["release"] for r in pairs])
        self.ridge=np.eye(self.x.shape[1]+1)
        self.ridge[0,0]=.001

    def nominal(self,key):
        z=(key-self.center)/self.scale
        dist=np.mean((self.x-z)**2,axis=1)
        w=np.exp(-dist*.7)
        features=np.c_[np.ones(len(self.x)),self.x-z]
        coeff=np.linalg.solve(features.T@(w[:,None]*features)+2*self.ridge, features.T@(w[:,None]*self.y))
        return coeff[0],w

    def choose(self,key):
        offset,w=self.nominal(key)
        # The goal and ordinary variation are learned from actual scored encounters.
        good=w*self.paid
        target=np.average(self.y,weights=good,axis=0)
        deviation=offset-target
        residual=np.linalg.norm(self.y-target,axis=1)
        ordinary=np.average(residual,weights=good)
        if np.linalg.norm(deviation)<ordinary:
            return np.zeros(5)
        z=(key-self.center)/self.scale
        weight=np.exp(-.7*np.mean((self.tx-z)**2,axis=1))
        # Bound the influence of many alternatives from one physical starting release.
        for i in np.unique(self.ids):
            mask=self.ids==i
            weight[mask]/=max(1.,weight[mask].sum()/3.)
        a=self.actions
        effect=np.linalg.solve(a.T@(weight[:,None]*a)+np.diag([.18,.035]),a.T@(weight[:,None]*self.shift))
        # Small direct action bound preserves the remaining moving joints and the base swing.
        candidate=np.clip(np.linalg.solve(effect@effect.T+np.eye(2)*.019**2, -effect@deviation),[-.52,-.11],[.52,.11])
        anticipated=offset+candidate@effect
        if np.linalg.norm(deviation)-np.linalg.norm(anticipated-target)<.003:return np.zeros(5)
        return np.array([candidate[0],0,candidate[1],0,0])


class Readout(game.old.Feedback):
    def __init__(self,weights,model):
        super().__init__(weights)
        self.base_weights=np.asarray(weights).reshape(game.SHAPE)
        self.model=model
        self.moves=[]

    def command(self,x,q,ref,stride,lo,hi):
        if not self.latched and game.old.can_latch(x):
            self.w=self.base_weights.copy()
            if self.model is not None:
                u=self.model.choose(cue_key(x,q,ref,self.prev_q))
                self.w[:3]+=u
                if np.any(u):self.moves.append((self.t+1,u.tolist()))
        return super().command(x,q,ref,stride,lo,hi)


def seal():
    ROOT.mkdir(exist_ok=True)
    path=ROOT/"protocol.json"
    if path.exists():return _read(path)
    pool=game.C.mixed.h.old.base.low.pool
    raw=pool.measured_launches(game.G.FEEDS)
    _,_,seeds,deny,bounds,_=pool.reference.candidate_pool()
    for f in game.G.manifests(before=445):
        for r in game.G.fresh.records(_read(f)):
            i=r.get("id",r.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    used={fp(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,bounds)):
        if i%16==2 and fp(i) not in used:
            ids.append(i);used.add(fp(i))
    rng=np.random.default_rng(4451203)
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(v)
        return v
    cards=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",reply_seed=seed())
           for j,i in enumerate(rng.permutation(ids).tolist()[:100])]
    cards.sort(key=lambda c:game.C.central_draw(c,0)[0])
    candidates=[cards[int(i)] for group in np.array_split(np.arange(len(cards)),4) for i in rng.choice(group,4,replace=False)]
    rng.shuffle(candidates)
    p=dict(cards=candidates,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in candidates},
           policy="Estimate where the approaching observed ball will pass across the measured blade face with G5. "
           "Estimate signed joint effects from previously executed same-ball actions on different postures. "
           "Use one bounded yaw/elbow feedback adjustment toward the local mean footprint of paid strokes. "
           "Causally measured at each inbound gate, regularized by empirical dispersion. Native contact never enters fitting or acting.",
           inputs={str(f):_hash(f) for f in [*SOURCES,RECEIVES/"practice.json.gz",family.ROOT/"practice.json.gz",board.MAP,base.SEED_MAP]})
    _write(path,p)
    return p


def fit():
    n,p=corpus()
    output=dict(nominal=n,changes=p)
    _write(ROOT/"observations.json.gz",output)
    actual=[r for r in n if r["native_radius_audit_only"] is not None]
    lengths=lambda rows:np.linalg.norm([r["offset"] for r in rows],axis=1)
    fits=[]
    for ident in sorted(set(r["release"] for r in n)):
        a=[r for r in n if r["release"]!=ident];b=[r for r in n if r["release"]==ident]
        m=FootprintModel(a,p)
        for r in b:
            z,_=m.nominal(r["key"])
            fits.append(dict(id=ident,actual=r["offset"],predicted=z.tolist(),mean=m.y.mean(0).tolist(),paid=r["paid"]))
    error=lambda key:float(np.sqrt(np.mean([np.sum((np.asarray(r[key])-r["actual"])**2) for r in fits])))
    check=dict(public_native_r=float(np.corrcoef(lengths(actual),[r["native_radius_audit_only"] for r in actual])[0,1]),
               contacts_checked=len(actual),observed=len(n),distinct=len(set(r["release"] for r in n)),
               actual_action_contrasts=len(p),contrast_releases=len(set(r["release"] for r in p)),
               paid_median_radius_m=float(np.median(lengths([r for r in n if r["paid"]]))),
               unpaid_median_radius_m=float(np.median(lengths([r for r in n if not r["paid"]]))),
               leave_release_out_rms_m=error("predicted"),constant_rms_m=error("mean"))
    _write(ROOT/"calibration.json",check)
    print(check,flush=True)


def play(core):
    plan=seal()
    f=ROOT/"observations.json.gz"
    if not f.exists():fit()
    data=_read(f)
    model=FootprintModel(data["nominal"],data["changes"])
    game.world_init([core],Value("i",0))
    w=_read(base.SEED_MAP)["weights"]
    out=ROOT/"games.json.gz"
    rows=_read(out) if out.exists() else []
    for card in plan["cards"][len(rows):]:
        old=Readout(w,None);new=Readout(w,model)
        rr,t=paired.play_pair(game.WORLD,card,plan["shots"][str(card["id"])],old,new)
        rows.append(dict(id=card["id"],base=rr[0],learned=rr[1],common_ticks=t,proposals=new.moves))
        _write(out,rows)
        print("physical",len(rows),rr[0]["own"],rr[1]["own"],len(new.moves),flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=("fit","play"));parser.add_argument("--core",type=int,default=3)
    args=parser.parse_args();seal()
    if args.stage=="fit":fit()
    else:play(args.core)
