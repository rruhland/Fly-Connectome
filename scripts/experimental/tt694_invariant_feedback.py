"""Learn the strength of encoder feedback while preserving every demonstrated command."""
import os,sys
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt679_followup_check as C
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

D,T,H = C.D,C.T,C.F.F
ROOT = Path("artifacts/tt694_invariant_feedback")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"moments.npz"
SEED = 694
N = 4


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    C.check()
    p = T.check()
    inputs = [Path(__file__),Path(H.__file__),Path(T.__file__),H.CPP,T.MODEL,T.PLAN,C.PLAN,C.B.BANK,
              Path(D.E.T.J.__file__),*sorted(C.ROOT.glob("grades-*.json.gz"))]
    rows = _read(C.B.BANK)["rows"]
    groups = sorted({v["case"]["parent"] for v in rows},key=lambda x:digest_json([SEED,x]))
    assert len(groups)==36
    batches = [[i for i,v in enumerate(rows) if v["case"]["parent"] in groups[j:j+3]]
               for j in range(0,len(groups),3)]
    _write(PLAN,dict(batches=batches,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in inputs},
        method="Use the 960 TT655 demonstrations to learn joint rates and their concurrent body states "
               "from the same optical regression. Issue predicted rate plus gain times the deviation "
               "between predicted and measured body. Any gain preserves the pointwise teaching "
               "equations on each original rate and body pair. Vary six log gains, one for each of "
               "position, movement and lag in arm vs wrist. Recompute the feedforward contribution "
               "for each gain. Start at TT655 and learn by antithetic parameter perturbations over "
               "12 batches of three parent games. Four random directions for the entire batch, "
               "in both signs, per update. Reward legality, then placement and bounded nominal cost. "
               "Compare zero, carried center before each update and center updated with same "
               "differences with random signs. Measure first attempts per observation throughout. "
               "All practice is nominal, with TT655's earlier exposure to TT573 acknowledged.",
        gate="Proceed to the separate TT568 measurements only with >=6 net legal gains over TT655 "
             "across 620 first attempts, beating random signs by >=4, losing <=10 already legal "
             "shots and no drop in high placement count. Require >=4 net gains and <=3 losses on "
             "each of TT568 and TT571 before native testing."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    check()
    start = process_time()
    states = []
    for g in T.check()["games"]:
        for h,t,*_ in D.E.T.examples(g):
            states.append([T.B.body(h[i]["q"],h[i-1]["q"],h[i]["ref"]) for i in range(t,t+10)])
    with np.load(T.MODEL) as z:
        v,gain = z["values"],z["gain"]
        np.testing.assert_allclose(v[:,0]+np.array(states)@gain.T,v[:,2],atol=1.e-10)
    np.savez_compressed(MODEL,s=states)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),cpu=process_time()-start))


def gains(k,params):
    factors = np.exp(np.asarray(params).reshape(-1,2,3))
    return k[None]*np.repeat(factors[:,[0,0,0,1,1]],5,axis=2)


def encode(rate,s,ks):
    return rate[None]+np.einsum("jmi,ti->jtm",ks,s)


class Policy:
    def __init__(self):
        assert _read(ROOT/"fit.json")["model"]==_hash(MODEL)
        with np.load(T.MODEL) as z,np.load(MODEL) as f:
            self.opt = D.E.T.J.Prior(z["x"][:,:6],np.concatenate([z["values"][:,0],f["s"]],axis=2))
            self.k = z["gain"]

    def read(self,x,params):
        moments = self.opt.predict(x).reshape(10,20)
        ks = gains(self.k,params)
        return encode(moments[:,:5],moments[:,5:],ks),ks


def grade(g,drives,ks,q,prev,ref,stride):
    # TT656 allows distinct feedback weights for each trial in its own buffer.
    sim = g.engine.predict
    n = len(drives)
    buf = np.zeros((n,H.P.HORIZON+H.P.TAIL,6))
    buf[:,:10,:5] = drives
    buf.reshape(n,-1)[:,60:80] = np.r_[q[:5],prev[:5],ref[:5],stride[:5]]
    buf.reshape(n,-1)[:,80:155] = ks.reshape(n,-1)
    feedback = np.zeros((n,9))
    with patch.object(sim,"trial",H.compiled()):
        _,v = sim.trajectories(buf,H.P.AIM,H.P.HORIZON*H.P.DT,feedback=feedback)
    loss,ok = H.P.cost(v,feedback)
    return np.column_stack([loss,ok,np.where(ok,v[:,7]-abs(v[:,6]),0.)])


def evaluate(g,actor,stride,row,params):
    k,q,ref = D.packet(row)
    drives,ks = actor.read(k[:6],params)
    h = row["history"]
    D.T.fast.load_state(g,h,24)
    return grade(g,drives,ks,q,np.array(h[23]["q"]),ref,stride)


def reward(v):
    cost,ok,setup = np.moveaxis(v,-1,0)
    return ok*(1.+.25*np.clip((setup-.3)/.97,0,1))-.07*np.tanh(cost/4.)


def improve(center,directions,contrast):
    d = contrast@directions
    return np.clip(center+.14*d/max(np.linalg.norm(d),.01),-.7,.7)


def summary(y):
    ok = y[:,:,1].astype(bool)
    return dict(legal=ok.sum(0).tolist(),high=((y[:,:,2]>=1.)&ok).sum(0).tolist(),
                gains=(ok&~ok[:,:1]).sum(0).tolist(),losses=(~ok&ok[:,:1]).sum(0).tolist(),
                reward=reward(y).mean(0).tolist())


def run():
    p = check()
    data = _read(C.B.BANK)["rows"]
    old = {v["i"]:v for f in sorted(C.ROOT.glob("grades-*.json.gz")) for v in _read(f)["rows"]}
    rng = np.random.default_rng(SEED)
    center,scrambled = np.zeros((2,6))
    actor,stride = Policy(),D.prior.limits()[0]
    H.compiled()
    logs,results = [],[]
    with D.E.grade_environment() as g:
        start = process_time()
        for j,ids in enumerate(p["batches"]):
            vectors = rng.normal(size=(N,6))
            vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
            probes = np.vstack([np.zeros(6),center,scrambled,center+.46*vectors,center-.46*vectors])
            y = np.stack([evaluate(g,actor,stride,data[i],probes) for i in ids])
            np.testing.assert_allclose(y[:,0],[old[i]["direct"] for i in ids],rtol=0,atol=1.e-7)
            results.append(y[:,:3])
            r = reward(y).mean(0)
            contrast = r[3:3+N]-r[3+N:]
            signs = rng.choice([-1.,1.],N)
            center = improve(center,vectors,contrast)
            scrambled = improve(scrambled,vectors,contrast*signs)
            logs.append(dict(batch=j,params=probes.tolist(),grades=y.tolist(),signs=signs.tolist(),
                             center=center.tolist(),scrambled=scrambled.tolist()))
            print(j,summary(y[:,:3])["legal"],round(process_time()-start,1),flush=True)
        cpu = process_time()-start
    total = np.concatenate(results)
    assert len(total)==620
    s = summary(total)
    base,main,ctrl = s["legal"]
    advance = main>=base+6 and main>=ctrl+4 and s["losses"][1]<=10 and s["high"][1]>=s["high"][0]
    f = ROOT/"practice.json.gz"
    _write(f,dict(protocol=_hash(PLAN),model=_hash(MODEL),steps=logs))
    result = dict(cpu=cpu,stats=s,advance=advance,center=center.tolist(),scrambled=scrambled.tolist())
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),practice=_hash(f),model=_hash(MODEL)))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    else:
        os.sched_setaffinity(0,{0})
        run()
