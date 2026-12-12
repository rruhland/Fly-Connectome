"""Direct late feedback in complete games, with local reliability learned from earned outcomes."""
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np

from . import tt630_movement_credit as P, tt697_anticipated_contact as C
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt708_stroke_trust")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"practice.npz"
T,A,D,F = P.T,P.A,C.D,C.T
ROLES = ("carry","reset","frozen","drive")
SCALE = np.array([.023,.16,.11,.65,3.])


def features(x,radius):
    # Public estimate and motor prediction for a single proposed drive. No trajectory search.
    t = (-1.53-x[1])/x[4]
    return np.array([min(.12,radius),x[0]+t*x[3],x[2]+t*x[5]-4.905*t*t,x[3],60.*t])/SCALE


def counts(context,keys,outcomes,weight):
    # Zero denotes an unobserved alternative, +1 a legal return and -1 an actual mistake.
    w = weight*np.exp(-.5*np.sum((keys-context)**2,axis=1))
    return w@(outcomes>0),w@(outcomes!=0)


class Memory:
    def __init__(self,role,state=None):
        self.role = role
        self.keys,self.labels = [],[]
        if state:
            self.keys = list(state["keys"])
            self.labels = list(state["labels"])

    @property
    def n(self):
        return len(self.keys)

    def state(self):
        return dict(keys=self.keys.copy(),labels=self.labels.copy())

    def update(self,e,legal):
        if self.role in ("drive","frozen") or e is None:
            return
        y = [0,0]
        y[e["action"]] = 1 if legal else -1
        self.keys.append(e["context"])
        self.labels.append(y)

    def select(self,key,practice):
        good,n = counts(key,*practice,.35)
        before = (4.+good)/(5.+n)
        if self.n:
            w,k = counts(key,np.array(self.keys),np.array(self.labels),1.)
            good += w
            n += k
        probability = (4.+good)/(5.+n)
        action = int(self.role=="drive" or probability[1]>=probability[0])
        return dict(context=key.tolist(),action=action,estimate=probability.tolist(),initial=before.tolist())


class Model:
    def __init__(self,z):
        self.practice = z["keys"],z["labels"]
        self.actor = F.Policy()
        with np.load(C.S.MODEL) as motor:
            self.body = motor["a"],motor["b"],motor["readout"]
        self.mapper = C.O.BodyMap()
        self.limits = D.prior.limits()

    def read(self,x,q,prev,ref):
        k = D.E.T.J.key(x,q,ref,prev)
        d = self.actor.opt.predict(k[:6])[-50:]
        s = F.B.body(q,prev,ref)
        joints = C.anticipate(s[None,:],d[None,:],self.limits,self.actor.gain,self.body)
        pose = self.mapper.predict(joints[0])
        r = C.strike(np.asarray(x)[None,:],pose[None,:,:])[0,4]
        return features(x,r),d.reshape(10,5)


class Player(P.Player):
    def award(self,legal):
        e = self.active.get("choice") if self.active else None
        self.memory.update(e,legal)
        self.updates.append(dict(t=self.tick-1,legal=legal,eligibility=e,
                                 onset=self.active["start"] if self.active else None))
        self.active = None
        self.waiting = False

    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        if self.active is None and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            self.active = dict(start=self.tick,expired=False)
            self.windows.append(dict(t=self.tick,memory=digest_json(self.memory.state()),ticks=[]))
        a,v = self.active,u
        if a is not None:
            j = self.tick-a["start"]-10
            if x is not None and x[4]>.85:
                a["expired"] = True
            if j==0 and not a["expired"] and x is not None and x[4]<-.85:
                k,drive = self.model.read(x,q,self.past,ref)
                a.update(choice=self.memory.select(k,self.model.practice),drive=drive)
                self.windows[-1].update(x=x.tolist(),q=q.tolist(),prev=self.past.tolist(),
                                        ref=ref.tolist(),drive=drive.tolist())
            if "choice" in a and not a["expired"]:
                body = F.B.body(q,self.past,ref)
                if a["choice"]["action"]:
                    v = (np.r_[np.clip(a["drive"][j]-self.model.actor.gain@body,-.8,.8),0.]
                         if j<10 else np.zeros(6))
                self.windows[-1]["ticks"].append(dict(t=self.tick,s=body.tolist(),u=u.tolist()))
        self.changed += int(max(abs(v-u))>=.025)
        self.past = q.copy()
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    F.check()
    deck = _read(P.PLAN)["deck"]
    sources = [P.stock(None,i,None) for i in range(24)]
    practice = list(D.prior.records("practice"))
    held = {v["card"]["id"] for f in sources for v in _read(f)["points"]}
    assert len(practice)==148 and not held.intersection(r["case"][k] for r in practice for k in ("id","parent"))
    for i,f in enumerate(sources):
        z = _read(f)
        assert z["complete"] and A.S.match.verify_stream(z,deck,i)==z["returns"]
    offsets = Path("artifacts/tt699_grazing/summary.json")
    outcomes = Path("artifacts/tt698_motor_resolution/summary.json")
    radius = _read(offsets)["data"]["practice"]["estimate"]
    drives = np.array(_read(outcomes)["grades"])[:,0,1]
    stock = np.array([r["grade"]["ok"][0] for r in practice],int)
    assert stock.sum()==115 and drives.sum()==133
    keys = np.stack([features(v["history"][24]["x"],r) for v,r in zip(practice,radius,strict=True)])
    labels = 2*np.c_[stock,drives]-1
    np.savez_compressed(BANK,keys=keys,labels=labels)
    files = [Path(__file__),Path(T.__file__),Path(P.__file__),Path(T.game.__file__),Path(F.__file__),
             Path(C.__file__),Path(C.H.__file__),Path(C.O.__file__),C.O.MAP,F.PLAN,F.MODEL,
             C.S.MODEL,offsets,outcomes,BANK,P.PLAN,*sources,
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"] if g["role"]=="practice"]]
    _write(PLAN,dict(deck=deck,roles=ROLES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="TT571 historical 24 complete streaks in original order. At cue+10 use one predicted "
        "TT655 paddle offset from TT691 motor observations, crossing time and location, and lateral "
        "velocity. Choose between TT553 and ten TT655 direct feedback steps then hold until visible "
        "departure or reward. For each action estimate local reliability from the same 148 paired "
        "nominal TT568 outcomes weighted .35, Gaussian similarity and four prior successes and one "
        "failure. Add each real result at weight one for the executed action alone. Ties to drive. "
        "No candidate rollout, hidden state or teacher during play. Carry learns across starts. Reset "
        "keeps only practice at the start of each streak. Frozen uses practice only. Drive always "
        "uses the direct feedback intervention. Compare original TT553 and all four full streams. "
        "Re-serve after opponent misses with earned count unchanged. TT571 has been used for prior "
        "development including studies of the forecast. No fresh qualification.",
        gate="Advance carried learning only if it exceeds every comparator on median and total returns "
        "with <=2 zeros, and improves paired first-shot successes vs TT553. If only the fixed drive "
        "exceeds TT553 on both median and total with no more zeros, retain it for separate historical "
        "testing. Check public credit, commands and first offers. Reissue the longest carried streak."))


def context():
    loader = SimpleNamespace(MODEL=BANK,Forecast=Model,check=F.check,segments=P.OLD_FORECAST.segments)
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Memory=Memory,Player=Player,ROLES=ROLES,
                          old=SimpleNamespace(path=P.stock),forecast=loader)


if __name__=="__main__":
    cmd = sys.argv[1]
    if cmd=="design":
        design()
    else:
        assert cmd in ROLES
        with context():
            T.run(cmd)
