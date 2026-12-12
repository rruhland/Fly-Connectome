"""Learn a motor reflex for large forecast blade offsets by paired practice in a learned body."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt699_grazing as R, tt686_continual_repair as B
from .tt4_transfer_trial import _read,_write,_hash

C,T,D,F = R.C,R.T,R.D,R.F
ROOT = Path("artifacts/tt700_centering_reflex")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"reflex.npz"
ROLES = ("base","context","pooled","reversed")
AMPLITUDE = .2
BASIS = np.eye(25).reshape(25,5,5).repeat(2,axis=1).reshape(25,50)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    C.check()
    prior = R.ROOT/"summary.json"
    assert _read(prior)["trigger"]
    files = [Path(__file__),Path(C.__file__),Path(B.__file__),C.PLAN,R.PLAN,prior,C.A.C.B.BANK,
             C.S.MODEL,T.MODEL,F.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Practice opposite joint changes of 0.2 rate for each consecutive pair of controls "
        "on 620 TT678 arrivals using the TT691 learned arm model and TT697 forecast. Measure changes "
        "in tangential contact offset and predicted outgoing velocity. Fit a regularized inverse "
        "for reducing offset subject to limiting outgoing change and motor effort. Store the motor "
        "response maps. At +10 forecast one direct TT655 movement, apply a single bounded response "
        "if the TT699 projected radius is >=60mm, targeting 40mm. Interpolate gains over the 32 "
        "closest practice contexts. Compare pooled gain, reversing the correction, and unmodified. "
        "No motor variation or grading at execution. All labels use isolated nominal scoring.",
        gate="In TT568 practice, then only on success in TT571, require >=4 net legal gains, <=2 losses, "
        "more legal than pooled and reversed, and mean modeled closest distance reduced >=5mm across "
        "flagged shots. Require no loss of more than 2 good setups. If either fails stop before live."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    C.check()


def projection(s,x,d,actor,limits,model,mapper):
    q = C.anticipate(s,d,limits,actor.gain,model)
    poses = mapper.predict(q.reshape(-1,5)).reshape(len(x),11,6)
    return C.strike(x,poses)


def tangent(z):
    n,r = z[:,5:8],z[:,1:4]
    return r-n*(n*r).sum(1,keepdims=True)


def task(z):
    return np.c_[tangent(z)/.012,z[:,18:21]/.45]


def inverse(variation):
    # Training only. Each column describes one pair of opposite commands.
    m = variation.transpose(0,2,1)
    response = np.linalg.solve(m@m.transpose(0,2,1)+.15*np.eye(6),m)
    return response[:,:3,:]@(AMPLITUDE*BASIS)


def key(k,s,z):
    return np.c_[k,s[:,:5]/.35,z[:,0]/.025,z[:,5:8]/.2]


def fit():
    check()
    actor,limits,mapper = T.Policy(),D.prior.limits(),C.O.BodyMap()
    with np.load(C.S.MODEL) as f:
        model = f["a"],f["b"],f["readout"]
    rows = _read(C.A.C.B.BANK)["rows"]
    assert len(rows)==620
    start = process_time()
    contexts,coeff = [],[]
    for i in range(0,len(rows),25):
        k,s,x,d = [np.stack(t) for t in zip(*[C.packet(r,actor)[:4] for r in rows[i:i+25]])]
        z = projection(s,x,d,actor,limits,model,mapper)
        move = d[:,None,:]+AMPLITUDE*np.vstack([BASIS,-BASIS])
        b = projection(s.repeat(50,0),x.repeat(50,0),move.reshape(-1,50),actor,limits,model,mapper)
        a = task(b).reshape(len(s),2,25,6)
        coeff.append(inverse((a[:,0]-a[:,1])*.5))
        contexts.append(key(k,s,z))
    np.savez_compressed(MODEL,keys=np.vstack(contexts),gain=np.vstack(coeff))
    _write(ROOT/"fit.json",dict(model=_hash(MODEL),protocol=_hash(PLAN),cpu=process_time()-start))


def correction(z,gain):
    offset = tangent(z[None,:])[0]
    length = np.linalg.norm(offset)
    if z[4]<.060:
        return np.zeros(50)
    drive = -offset/max(length,1.e-9)*(length-.04)/.012@gain
    return drive/max(1.,np.max(abs(drive))/.38)


def predict(k,s,z,library):
    keys,gain = library
    distances = np.linalg.norm(keys-key(k[None,:],s[None,:],z[None,:]),axis=1)
    idx = np.argsort(distances,kind="stable")[:32]
    local = np.average(gain[idx],axis=0,weights=np.maximum(distances[idx],.12)**-2)
    change = correction(z,local)
    return np.stack([np.zeros(50),change,correction(z,gain.mean(0)),-change])


def stats(a):
    ok = a[:,:,1].astype(bool)
    n = ok.sum(0)
    lost = (ok[:,:1]&~ok).sum(0)
    high = (a[:,:,2]>=1.).sum(0)
    mm = 1000.*a[:,:,3].mean(0)
    advance = bool(n[1]>=n[0]+4 and lost[1]<=2 and n[1]>max(n[2:]) and mm[1]<=mm[0]-5
                   and high[1]>=high[0]-2)
    return dict(legal=n.tolist(),gain=(ok&~ok[:,:1]).sum(0).tolist(),lost=lost.tolist(),
                high=high.tolist(),mean_mm=mm.tolist(),advance=advance)


def run(mode):
    check()
    assert mode in ("practice","transfer")
    if mode=="transfer":
        assert _read(ROOT/"practice.json")["advance"]
    meta = _read(ROOT/"fit.json")
    assert meta["model"]==_hash(MODEL) and meta["protocol"]==_hash(PLAN)
    with np.load(MODEL) as f:
        library = f["keys"],f["gain"]
    with np.load(C.S.MODEL) as f:
        model = f["a"],f["b"],f["readout"]
    rows = list(D.prior.records(mode))
    actor,limits,mapper = T.Policy(),D.prior.limits(),C.O.BodyMap()
    old = _read(R.ROOT/"summary.json")["data"][mode]["estimate"]
    k,s,x,d = [np.stack(t) for t in zip(*[C.packet(r,actor)[:4] for r in rows])]
    z = projection(s,x,d,actor,limits,model,mapper)
    np.testing.assert_allclose(z[:,4],old,atol=1.e-10,rtol=0.)
    active = np.flatnonzero(z[:,4]>=.06)
    scores = []
    F.F.compiled()
    with D.E.grade_environment() as g:
        start = process_time()
        for i in active:
            _,body = B.prepare(g,rows[i])
            drives = d[i]+predict(k[i],s[i],z[i],library)
            score = B.grade(g,actor,body,limits[0],drives)
            loss,ok,_,fb = F.F.score(g,drives.reshape(-1,10,5),actor.gain,*body,limits[0])
            np.testing.assert_array_equal(ok,score[:,1])
            scores.append(np.c_[score,fb[:,0],fb[:,1],fb[:,8]])
        cpu = process_time()-start
    a = np.stack(scores)
    prev = np.array(_read((C.ROOT if mode=="transfer" else R.R.ROOT)/"summary.json")["grades"])
    np.testing.assert_allclose(a[:,0,:3],prev[active,0],atol=1.e-8,rtol=0.)
    result = dict(stats(a),cpu=cpu,active=active.tolist(),roles=ROLES)
    print(result)
    _write(ROOT/(mode+".json"),dict(result,protocol=_hash(PLAN),model=_hash(MODEL),scores=a.tolist()))


if __name__=="__main__":
    cmd = sys.argv[1]
    if cmd=="design":
        design()
        fit()
    else:
        run(cmd)
