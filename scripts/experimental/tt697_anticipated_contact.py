"""Train a direct motor response to the predicted sensory consequence of the current drive."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt680_oblique_lessons as A, tt666_report as P, tt691_scheduled_tracking as S
from . import tt395_optical_board as O
from .tt4_transfer_trial import _read,_write,_hash

D,T,F,H = A.D,A.T,A.F,S.H
ROOT = Path("artifacts/tt697_anticipated_contact")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"policy.npz"
ROLES = ("base","raw","linear","predicted","scrambled")
RANK = 12


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _,a = A.collect("rest")
    _,b = P.collect()
    S.check()
    assert _read(S.ROOT/"fit.json")["model"]==_hash(S.MODEL)
    files = [Path(__file__),Path(H.__file__),Path(O.__file__),Path(F.__file__),F.F.CPP,O.MAP,
             S.MODEL,S.PLAN,A.PLAN,A.C.B.BANK,T.PLAN,T.MODEL,D.T.PLAN,F.PLAN,*a,*b,
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Reconstruct the first eight opposite motor variation pairs from all 217 TT680 and "
               "148 TT666 lessons. Train on signed reward differences with legality and a placement "
               "bonus. Use one anticipated movement from the learned TT689 motor response (TT691 "
               "refit), the calibrated TT395 paddle map and a short gravity projection. No native "
               "contact clock or future measurements. A ridge fit predicts the reward difference "
               "from the product of motor deviation and baseline strike features. The motor head "
               "reads the fitted coefficients directly to emit one change in the 12 principal "
               "variation directions. Compare the raw public input, linear motion fit on the same "
               "data, scrambled associations and no correction. No candidate evaluation in the actor. "
               "Grade every direct policy on the 178 separate TT571 historical inputs. All grading "
               "is in the same nominal model. No qualification.",
        gate="Require predicted contact to beat all other roles on legality, >=5 net gains with "
             "<=4 losses vs prior and no drop in high placements. Otherwise stop this contact head. "
             "The TT571 panel is a historical development test, not a fresh roster."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())


def packet(r,actor):
    k,q,ref = D.packet(r)
    s = T.B.body(q,r["history"][23]["q"],ref)
    base,factors = F.prior(actor.opt,k[:6])
    return k,s,np.asarray(r["history"][24]["x"]),base,factors


def anticipate(s,d,limits,gain,model):
    # Only the one TT655 efference copy is encoded. No alternative actions are scored.
    stride,lo,hi = [a[:5] for a in limits]
    q = [s[:,:5]]
    for drive in d.reshape(-1,10,5).transpose(1,0,2):
        u = np.clip(drive-s@gain.T,-.8,.8)
        ref = s[:,:5]+s[:,10:]
        dr = np.clip(ref+stride*u,lo,hi)-ref
        s = H.step(s,dr,model)
        q.append(s[:,:5])
    return np.stack(q,axis=1)


def strike(x,poses):
    # Locate the first inward plane crossing, using the nearest sample if it never occurs.
    t = np.arange(11)[None,:,None]/60.
    gravity = np.array([0.,0.,-9.81])
    ball = x[:,None,:3]+x[:,None,3:]*t+.5*gravity*t*t
    center,n = poses[:,:,:3],poses[:,:,3:]
    n = n*np.where(n[:,:,1:2]<0.,-1.,1.)
    rel = ball-center
    gap = np.sum(rel*n,axis=2)-.023
    passes = gap<=0.
    j = np.where(passes.any(1),np.argmax(passes,axis=1),np.argmin(abs(gap),axis=1)).clip(1,10)
    i = np.arange(len(j))
    proportion = np.clip(gap[i,j-1]/np.maximum(gap[i,j-1]-gap[i,j],1.e-6),0.,1.)[:,None]
    def mix(y):
        return (1.-proportion)*y[i,j-1]+proportion*y[i,j]
    time = (j[:,None]-1+proportion)/60.
    face = mix(n)
    face /= np.maximum(np.linalg.norm(face,axis=1,keepdims=True),1.e-9)
    v = x[:,3:]+gravity*time
    speed = 60.*(center[i,j]-center[i,j-1])
    turn = 60.*(n[i,j]-n[i,j-1])
    off = mix(rel)
    normal = np.sum(off*face,axis=1,keepdims=True)
    distance = np.linalg.norm(off-normal*face,axis=1,keepdims=True)
    closing = np.sum((speed-v)*face-turn*off,axis=1,keepdims=True)
    depart = v+1.84*closing*face
    return np.column_stack([time,off,distance,face,turn,speed,v,closing,depart,abs(depart[:,0])])


def features(k,s,x,d,actor,limits,models):
    mapper = O.BodyMap()
    out = dict(raw=k)
    for name,model in models.items():
        q = anticipate(s,d,limits,actor.gain,model)
        pose = mapper.predict(q.reshape(-1,5)).reshape(len(k),11,6)
        out[name] = strike(x,pose)
    return out


def fit_response(z,action,y):
    mean,std = z.mean(0),np.maximum(1.e-5,z.std(0))
    phi = np.c_[np.ones(len(z)),np.tanh((z-mean)/std)]
    cross = np.einsum("ik,ijt->ijtk",phi,action).reshape(y.size,-1)
    # Fit linear action advantage conditional on the predicted body and ball encounter.
    mat = np.linalg.solve(cross.T@cross+.15*len(cross)*np.eye(cross.shape[1]),cross.T@y.ravel())
    w = mat.reshape(action.shape[2],-1)
    amp = np.sqrt(np.mean(np.sum((phi@w.T)**2,axis=1)))
    return mean,std,w/max(amp,1.e-9)


def emit(z,head,modes):
    mean,std,w = head
    g = np.c_[np.ones(len(z)),np.tanh((z-mean)/std)]@w.T
    # A typical probe has whitened length sqrt(rank). Cap each change below half that length.
    r = np.linalg.norm(g,axis=1,keepdims=True)
    return (.25*np.sqrt(len(modes))*g/np.maximum(1.,r/1.8))@modes


def acquire(actor):
    da = _read(A.C.B.BANK)["rows"]
    db = list(D.prior.records("practice"))
    a,_ = A.collect("rest")
    b,_ = P.collect()
    pack,changes,rewards,parents = [],[],[],set()
    for data,source,seed in ((da,a,A.SEED),(db,b,F.SEED)):
        for v in source:
            row = data[v["i"]]
            assert row["case"]["arrival"]==v["arrival"]
            parents.add(row["case"]["parent"])
            k,s,x,base,factors = packet(row,actor)
            np.testing.assert_allclose(base,v["original"],rtol=0,atol=1.e-9)
            rng = np.random.default_rng([seed,v["i"]] if source is a else seed+v["i"])
            offsets = F.propose(base,factors,rng)-base
            assert len(offsets)==16 and v.get("used",list(range(17)))[:17]==list(range(17))
            grades = np.array(v["outcomes"])[1:17]
            values = F.credit.reward(grades[:,1],grades[:,2])
            pack.append((k,s,x,base))
            changes.append(offsets[:8])
            rewards.append(values[:8]-values[8:])
    return [np.stack(z) for z in zip(*pack)],np.array(changes),np.array(rewards),parents


def run():
    check()
    actor,limits = T.Policy(),D.prior.limits()
    start = process_time()
    with np.load(S.MODEL) as z:
        nonlinear = z["a"],z["b"],z["readout"]
    learn,_ = H.traces(dict(use=T.check()["use"],held=[]))
    models = dict(predicted=nonlinear,linear=H.learn(learn,"linear"))
    packets,deltas,y,parents = acquire(actor)
    assert y.shape==(365,8)
    x = features(*packets,actor,limits,models)
    variations = deltas.reshape(-1,50)
    _,s,v = np.linalg.svd(variations,full_matrices=False)
    scales = s[:RANK]/np.sqrt(len(variations))
    modes = scales[:,None]*v[:RANK]
    action = (deltas@v[:RANK].T)/scales
    heads = {name:fit_response(z,action,y) for name,z in x.items()}
    signs = np.random.default_rng(697).choice([-1.,1.],size=y.shape)
    heads["scrambled"] = fit_response(x["predicted"],action,signs*y)
    np.savez_compressed(MODEL,modes=modes,**{f"{k}_{i}":a for k,t in models.items()
        for i,a in enumerate(t)},**{f"head_{k}_{i}":a for k,t in heads.items() for i,a in enumerate(t)})
    fit = process_time()-start
    rows = list(D.prior.records("transfer"))
    assert len(rows)==178 and not set(r["case"]["parent"] for r in rows).intersection(parents)
    start = process_time()
    pk = [np.stack(z) for z in zip(*[packet(r,actor)[:4] for r in rows])]
    z = features(*pk,actor,limits,models)
    z["scrambled"] = z["predicted"]
    all_changes = np.stack([np.zeros_like(pk[3])]+[emit(z[k],heads[k],modes) for k in ROLES[1:]],axis=1)
    inference = process_time()-start
    F.F.compiled()
    grades = []
    with D.E.grade_environment() as g:
        start = process_time()
        for i,r in enumerate(rows):
            _,q,ref = D.packet(r)
            h = r["history"]
            D.T.fast.load_state(g,h,24)
            a = F.grade(g,pk[3][i]+all_changes[i],actor.gain,q,np.array(h[23]["q"]),ref,limits[0])
            grades.append(a)
        cpu = process_time()-start
    y = np.stack(grades)
    ok = y[:,:,1].astype(bool)
    n = ok.sum(0)
    high = (y[:,:,2]>=1.).sum(0)
    lost = (~ok&ok[:,:1]).sum(0)
    passed = bool(n[3]>=n[0]+5 and n[3]>max(n[1],n[2],n[4]) and lost[3]<=4 and high[3]>=high[0])
    result = dict(legal=n.tolist(),high=high.tolist(),lost=lost.tolist(),gain=(ok&~ok[:,:1]).sum(0).tolist(),
        fit=fit,inference=inference,cpu=cpu,advance=passed)
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),model=_hash(MODEL),roles=ROLES,grades=y.tolist()))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
