"""Learn a local body correction from public, earned camera/encoder examples during play."""
from argparse import ArgumentParser
from collections import defaultdict, deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt462_streak_match as match
from . import tt463_reactive_repair as opponent
from . import tt464_opponent_reliability as bank
from . import tt468_observed_error_servo as body
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt471_online_body_examples")
PLAN = ROOT / "protocol.json"
PRIOR = ROOT / "public-examples.json.gz"
M = match.motor
BASE_ACTOR = M.Actor
SOURCES = [Path("artifacts/tt455_memory_integration")/f"{stage}-incumbent.json.gz"
           for stage in ("practice","held")]
BALL_SCALE = np.array([.15,.095,.12,.85,1.35,1.3])
BODY_SCALE = np.array([.055,.055,.52])
ROLES = ("frozen","online")


def signal(x,current,older):
    body_motion = body.blade_signals(x,current,older,2*body.DT)
    return np.r_[np.asarray(x[:6])/BALL_SCALE,body_motion/BODY_SCALE]


def eligible(x):
    return x is not None and M.RANGE[0]<x[1]<M.RANGE[1] and x[4]<-1.1


class Receive:
    """Associate observed incoming frames with scores using only public referee events."""
    def __init__(self,store):
        self.far = self.paid = 0
        self.pending = defaultdict(list)
        self.store = store

    @property
    def index(self):
        return max(1,self.far + int(self.far<=self.paid))

    def sample(self,z):
        self.pending[self.index].append(z.tolist())

    def events(self,events):
        for e in events:
            if e["kind"]=="legal_return":
                if e["side"]==-1:
                    self.far += 1
                elif self.far>self.paid:
                    self.paid = self.far
                    self.store(True, self.pending.pop(self.far,[]))
            elif e["kind"]=="point" and self.far>self.paid:
                self.store(False,self.pending.pop(self.far,[]))


def add_frames(rows,positive,frames):
    # Cap the influence of a slow observed flight. Samples from every stage of the approach remain eligible.
    if frames:
        select=np.linspace(0,len(frames)-1,min(5,len(frames))).round().astype(int)
        rows.extend([int(positive),frames[i]] for i in select)


def initialize():
    ROOT.mkdir(exist_ok=True)
    sources = [*SOURCES, body.course.DATA, body.optical.MAP, bank.PLAN, match.checkpoint("carried"),
               Path(opponent.__file__),Path(__file__)]
    pins = {str(p):_hash(p) for p in sources}
    if PLAN.exists():
        plan=_read(PLAN)
        if pins!=plan["pins"] or _hash(PRIOR)!=plan["prior"]:
            raise ValueError("Changed registered inputs or initial memory")
        return plan
    rows=[]
    for source in SOURCES:
        for record in _read(source)["rows"]:
            eye=record["tt386"]["sensor"]
            pose=body.map_board().predict([s[2] for s in eye])
            ledger=Receive(lambda paid,frames:add_frames(rows,paid,frames))
            events=iter(e for e in record["events"] if e["kind"] in ("legal_return","point"))
            event=next(events,None)
            for j,(tick,x,*_) in enumerate(eye):
                while event is not None and event["time"]<=tick*body.DT:
                    ledger.events([event])
                    event=next(events,None)
                if j>=2 and eligible(x):
                    ledger.sample(signal(x,pose[j],pose[j-2]))
            if event is not None:
                ledger.events([event,*events])
    # Matched issued commands and attained encoder positions identify how to
    # move the body. Neither the legal label nor a simulator contact time is a fit variable.
    U,D,groups=map(np.asarray,zip(*body.effects(set()),strict=True))
    matrix=body.regression(U,D,groups,.19).T
    inverse=matrix.T@np.linalg.inv(matrix@matrix.T+.20*np.eye(3))
    _write(PRIOR,dict(rows=rows,inverse=inverse.tolist()))
    deck=_read(bank.PLAN)
    cards=deck["assessment"][:24]
    plan=dict(cards=cards,shots={str(c["id"]):deck["shots"][str(c["id"])] for c in cards},
              pins=pins,prior=_hash(PRIOR),source_frames=len(rows),body_pairs=len(U),
              study="First 24 preassigned TT464 games in order, with the TT463 opponent. Existing physical "
              "outcomes make these development games. Compare unchanged archived TT458, frozen retrieval and "
              "one chronological pass with identical initial memory. New fields receive RGB-derived optics, "
              "encoders and public legal outcomes only. Credit each incoming shot at its own score, including "
              "wins. No branches, re-serves after faults, or second attempts on a failed shot. Whole point "
              "lengths are development measures. Require gains in legal returns and median with no additional "
              "zeroes before an independent evaluation.")
    _write(PLAN,plan)
    return plan


class Memory:
    def __init__(self,rows,inverse):
        self.rows=list(rows)
        self.inverse=np.asarray(inverse)
        self.rebuild()

    def rebuild(self):
        self.values=[np.asarray([z for y,z in self.rows if y==i]).reshape(-1,9) for i in (0,1)]

    def update(self,paid,frames):
        if frames:
            add_frames(self.rows,paid,frames)
            self.rebuild()

    def correction(self,z):
        # Compare trajectories and present body motion. Choose an attained nearby
        # successful state instead of averaging incompatible successful movements.
        candidates=[]
        for cloud in self.values:
            optical=np.mean((cloud[:,:6]-z[:6])**2,axis=1)
            dist=optical+.45*np.mean((cloud[:,6:]-z[6:])**2,axis=1)
            j=int(np.argmin(dist))
            candidates.append((dist[j],optical[j],cloud[j,6:]))
        miss,paid=candidates
        if paid[1]>1.25 or miss[0]>=paid[0]:
            return np.zeros(5)
        confidence=(paid[0]-miss[0])/(.12+paid[0]+miss[0])
        displacement=(paid[2]-z[6:])*BODY_SCALE
        return np.clip(.58*confidence*(self.inverse@(displacement/body.SCALE)),-.34,.34)


def play(card,shot,memory,online):
    additions=[]
    def store(paid,frames):
        if online:
            add_frames(additions,paid,frames)
            memory.update(paid,frames)
    ledger=Receive(store)
    changes=[]
    class Actor(BASE_ACTOR):
        def begin(self):
            super().begin()
            self.poses=deque(maxlen=3)
        def command(self,x,q,ref,stride,lo,hi):
            u,k,p=super().command(x,q,ref,stride,lo,hi)
            if self.field is None:
                return u,k,p
            self.poses.append(q[:5].copy())
            if len(self.poses)<3 or not eligible(x):
                return u,k,p
            now,old=body.map_board().predict([self.poses[-1],self.poses[0]])
            z=signal(x,now,old)
            ledger.sample(z)
            delta=memory.correction(z)*float(M.gate(x[1]))
            v=np.clip(u[:5]+delta,np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5]),
                      np.minimum(.8,(hi[:5]-ref[:5])/stride[:5]))
            if np.max(abs(v-u[:5]))>.018:
                changes.append([self.t,ledger.index,(v-u[:5]).tolist()])
                u=u.copy()
                u[:5]=v
            return u,k,p
    world=M.WORLD[0]
    exchange=world[0].exchange
    def update(*args,**kwargs):
        step=exchange(*args,**kwargs)
        ledger.events(step[-1]["events"])
        return step
    with patch.object(M,"Actor",Actor),patch.object(world[0],"exchange",update),opponent.enabled([]):
        point=match.play_one(world,card,shot,"carried",0)
    return dict(point=point,added=additions,changes=changes)


def run(role,core):
    plan=initialize()
    prior=_read(PRIOR)
    memory=Memory(prior["rows"],prior["inverse"])
    path=ROOT/f"{role}.json.gz"
    out=_read(path) if path.exists() else dict(plan=_hash(PLAN),rows=[])
    if out["plan"]!=_hash(PLAN):
        raise ValueError("Wrong chronological experiment")
    for c,row in zip(plan["cards"],out["rows"]):
        if row["point"]["card"]!=c:
            raise ValueError("Saved learning history out of sequence")
        memory.rows.extend(row["added"])
    memory.rebuild()
    M.worker([core])
    for c in plan["cards"][len(out["rows"]):]:
        row=play(c,plan["shots"][str(c["id"])],memory,role=="online")
        out["rows"].append(row)
        _write(path,out)
        print(role,len(out["rows"]),row["point"]["closing_count"],len(row["changes"]),flush=True)
    if role=="online":
        _write(ROOT/"trained.json.gz",dict(plan=_hash(PLAN),rows=memory.rows,inverse=prior["inverse"]))


def grade():
    cards=initialize()["cards"]
    points={"incumbent":[_read(bank.ROOT/"candidate"/f"{c['index']:03d}.json.gz")["point"] for c in cards]}
    for role in ROLES:
        points[role]=[r["point"] for r in _read(ROOT/f"{role}.json.gz")["rows"]]
    result={}
    for role,rows in points.items():
        if [p["card"] for p in rows]!=cards:
            raise ValueError("Incomplete full-point panel")
        counts=[p["closing_count"] for p in rows]
        offers=[rally_outcomes(p["events"]) for p in rows]
        result[role]=dict(total=sum(counts),median=float(np.median(counts)),max=max(counts),
            playable_zeros=sum(bool(o) and not n for o,n in zip(offers,counts)),
            no_feeds=sum(not o for o in offers),powered=sum(r["powered"] for o in offers for r in o),
            points=counts)
    _write(ROOT/"results.json",result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","frozen","online","grade"))
    parser.add_argument("--core",type=int,default=2)
    args=parser.parse_args()
    if args.mode=="seal":
        initialize()
    elif args.mode=="grade":
        grade()
    else:
        run(args.mode,args.core)
