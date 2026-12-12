"""Distill coordinated preparation and finish. Measure each half against the other half supplied."""
import sys
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from . import tt668_native_crossover as N
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T,S,A,O,H = N.T,N.S,N.A,N.O,N.H
B,D = T.B,T.D
ROOT = Path("artifacts/tt669_terminal_feedback")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"teacher.npz"
MOVES = ("prior","pupil","true_end","true_start")
CLOCKS = (0,5,10)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    N.check()
    r = _read(N.ROOT/"summary.json")
    assert r["advance"] and r["protocol"]==_hash(N.PLAN)
    assert all(_hash(N.ROOT/f)==v for f,v in r["files"].items())
    T.check()
    files = [Path(__file__),Path(N.__file__),Path(B.__file__),Path(D.E.T.J.__file__),
             T.MODEL,T.PLAN,N.PLAN,N.ROOT/"summary.json",H.PLAN,O.PLAN,
             *(N.ROOT/f for f in r["files"]),*sorted(H.ROOT.glob("lessons-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Teach a time-varying tracking reflex with terminal emphasis at +10 from differential "
               "arm response on the same 516 TT655 pairs. Use all 960 earlier successful public "
               "trajectories to predict the desired early drive at +0 and +5. Keep TT655 late gain. "
               "On every TT652 flight adapt all three optical mappings by kernel ridge toward paired "
               "TT667 guides with nominally paid acquired finishes, excluding the whole test parent. "
               "Compare to the earlier-only prior, and give each half of the pupil the actual chosen "
               "complement for diagnosis. Native signed prefixes, real encoder feedback, cached public "
               "optics through +10 as in TT668, no further optical input. Audit landing width after play. "
               "Historical intervention only. No live score or clearance claim.",
        gate="Proceed to live camera transfer only if the pupil earns >=53/59, loses <=3 vs TT668 "
             "stock_original, has mean absolute lateral landing <=0.15 m and beats the prior. If "
             "unsuccessful, use a >=4 gap between supplied halves to localize a dominant bottleneck. "
             "Neither supplied half can be deployed."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def gains(w,stride):
    # Backwards Riccati recursion offline. Minimize final state error and early command changes.
    a,b = B.dynamics(w)
    b = b*stride[:5]
    q = np.diag(1/B.SCALE**2)
    p = 10*q
    ks = []
    for i in reversed(range(10)):
        k = np.linalg.solve(4*np.eye(5)+b.T@p@b,b.T@p@a)
        p = .1*q+a.T@p@(a-b@k)
        ks.append(k)
    return np.stack(ks[::-1])


def key(x):
    z = np.zeros(6)
    return D.E.T.J.key(x,z,z,z)[:6]


def early(h,prev,stride,gain):
    state = np.stack([B.body(v["q"],h[i-1]["q"] if i else prev,v["ref"]) for i,v in enumerate(h[:10])])
    u = np.diff(np.array([r["ref"][:5] for r in h[:11]]),axis=0)/stride[:5]
    assert abs(u).max()<=.800001
    return (u+np.einsum("ijk,ik->ij",gain,state)).reshape(2,25)


def fit():
    check()
    p = T.check()
    start = process_time()
    stride = D.prior.limits()[0]
    train,_ = B.data(dict(use=p["use"],held=[]))
    w = B.learn(train)
    with np.load(T.MODEL) as z:
        gain = z["gain"]
        late = z["values"][:,2].reshape(-1,50)
        keys = z["x"][:,:6]
    np.testing.assert_allclose(B.compile_gain(w,stride),gain)
    k = gains(w,stride)
    x,y = [],[]
    for g in p["games"]:
        for obs,t,*_ in D.E.T.examples(g):
            h = obs[t-10:t+1]
            x.append([key(h[i]["x"]) for i in CLOCKS])
            y.append(early(h,obs[t-11]["q"],stride,k).ravel())
    np.testing.assert_array_equal(np.array(x)[:,2],keys)
    assert len(x)==960
    np.savez_compressed(BANK,x=x,y=np.column_stack([y,late]),k=k,gain=gain)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),bank=_hash(BANK),cpu=process_time()-start))


def lessons():
    for f in sorted(H.ROOT.glob("lessons-*.json.gz")):
        yield from _read(f)["rows"]


def residual(x,y,k):
    # Smooth the observed differences from the earlier skill. A remote query gets zero adjustment.
    gram = np.exp(-.5*cdist(x,x,"sqeuclidean"))
    cross = np.exp(-.5*cdist(k[None],x,"sqeuclidean"))
    return (cross@np.linalg.solve(gram+2*np.eye(len(x)),y))[0]


class Student:
    def __init__(self):
        meta = _read(ROOT/"fit.json")
        assert meta["protocol"]==_hash(PLAN) and meta["bank"]==_hash(BANK)
        stride = D.prior.limits()[0]
        with np.load(BANK) as z:
            self.k,self.gain = z["k"],z["gain"]
            self.heads = [D.E.T.J.Prior(z["x"][:,i],v) for i,v in enumerate(np.split(z["y"],[25,50],axis=1))]
        data = []
        for r in lessons():
            if r["grades"][0][r["chosen"]][1]:
                h = _read(O.ROOT/f'case-{r["j"]:02}.json.gz')["history"]["guide"]
                prev = _read(O.source(r["j"]))["cut"]["prev"]
                y = [*early(h,prev,stride,self.k),np.array(r["target"])]
                x = [key(h[i]["x"]) for i in CLOCKS]
                np.testing.assert_array_equal(x[2],r["k"])
                data.append((r["parent"],x,[v-head.predict(a) for v,head,a in zip(y,self.heads,x,strict=True)]))
        self.group = np.array([v[0] for v in data])
        self.x = np.array([v[1] for v in data])
        self.delta = [np.stack([v[2][i] for v in data]) for i in range(3)]

    def predict(self,t,x,exclude,adapt):
        i = CLOCKS.index(t)
        v = key(x)
        y = self.heads[i].predict(v)
        if adapt:
            use = self.group!=exclude
            y += residual(self.x[use,i],self.delta[i][use],v)
        return y.reshape(-1,5)

    def act(self,mode,value,q,prev,ref,limits):
        assert mode=="optical"
        return np.r_[np.clip(value-self.gain@B.body(q,prev,ref),-.8,.8),0.]


def prefix(c,cut):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    pt = A.grade_record(c["origin"],c["point"])
    a.launch(pt["shot"],card=pt["card"])
    a.partner.reset(seed=pt["card"]["seed"])
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    tape = pt["actions"][:cut["t"]]
    assert digest_json(tape)==cut["prefix"]
    for u in tape:
        prev = a.joints.copy()
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    assert a.joints.tolist()==cut["q"] and ref.tolist()==cut["ref"] and prev.tolist()==cut["prev"]
    return O.save(a)


def issue(c,actor,init,z,h,mode,v):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    O.load(a,init)
    prev,ref = [np.array(z["cut"][k]) for k in ("prev","ref")]
    tape,obs = [],[]
    for i in range(11):
        q = a.joints.copy()
        x = h[i]["x"]
        obs.append(dict(x=x,q=q.tolist(),ref=ref.tolist()))
        if i==10:
            break
        if mode=="true_start":
            u = np.array(z["commands"][i])
        else:
            if i in CLOCKS:
                d = actor.predict(i,x,c["parent"],mode!="prior")
            u = np.r_[np.clip(d[i%5]-actor.k[i]@B.body(q,prev,ref),-.8,.8),0.]
        tape.append(u.tolist())
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
    if mode=="true_start":
        assert obs==h
    drive = np.array(v["target"]).reshape(10,5) if mode=="true_end" else actor.predict(10,x,c["parent"],mode!="prior")
    out = N.execute(c,O.save(a),obs,drive,actor,False)
    return dict(out,early=tape,at10=B.body(q,prev,ref).tolist())


def run(part):
    check()
    cases = O.check()["cases"]
    S.C.worker([part])
    actor = Student()
    for v in lessons():
        j = v["j"]
        if j%4!=part:
            continue
        f = ROOT/f"case-{j:02}.json.gz"
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            c,z = cases[j],_read(O.source(j))
            assert c["parent"]==v["parent"] and c["arrival"]==v["arrival"]
            h = _read(O.ROOT/f"case-{j:02}.json.gz")["history"]["guide"]
            init = prefix(c,z["cut"])
            results = {r:issue(c,actor,init,z,h,r,v) for r in MOVES}
            assert results["pupil"]["early"]==results["true_end"]["early"]
            _write(f,dict(protocol=_hash(PLAN),parent=c["parent"],i=v["i"],j=j,arrival=c["arrival"],
                          results=results,cpu=process_time()-start))
            print(j,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    else:
        run(int(sys.argv[1]))
