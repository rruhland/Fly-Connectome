"""Fit anisotropic local regression and evaluate held sensor states under nominal dynamics."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from . import tt640_sensitive_motion as T
from .tt4_transfer_trial import _read, _write, _hash

MODEL = T.ROOT/"motor.npz"
FIT = T.ROOT/"model.json"
ROLES = ("teacher",*T.ROLES)


def local(x,y,h,k,d):
    """Solve one matrix-weighted local affine regression for all ten time steps."""
    z = np.column_stack([np.ones(len(x)),x-k])
    w = 1./np.maximum(d,.12)**2
    w /= w.sum()
    h = h*(w/(w@np.trace(h,axis1=1,axis2=2)/5.))[:,None,None]
    n = 5*z.shape[1]
    gram = np.einsum("ni,nj,nab->iajb",z,z,h,optimize=True).reshape(n,n)
    target = np.einsum("ni,nab,ntb->iat",z,h,y,optimize=True).reshape(n,-1)
    gram.flat[::n+1] += np.r_[np.zeros(5),np.full(n-5,.025)]
    return np.linalg.solve(gram,target)[:5].T


class Model:
    def __init__(self,z):
        self.x,self.y,self.h = z["x"],z["y"],z["metric"]
        self.shuffled = self.h[z["order"]]
        self.tree = cKDTree(self.x)

    def query(self,k,role):
        d,i = self.tree.query(k,k=80)
        h = {"ordinary":np.broadcast_to(np.eye(5),self.h.shape),"weighted":self.h,"shuffled":self.shuffled}[role]
        return local(self.x[i],self.y[i],h[i],k,d)


def fit():
    p = T.check()
    if FIT.exists():
        raise FileExistsError(FIT)
    rows,groups,files = [],[],[Path(__file__),T.PLAN]
    cpu = 0.
    for g in p["games"]:
        if g["index"] in T.HELD:
            continue
        f = T.ROOT/f'train-{g["index"]:02}.json.gz'
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["index"]==g["index"]
        rows += z["rows"]
        groups.extend([z["index"]]*len(z["rows"]))
        files.append(f)
        cpu += z["cpu"]
    h = np.stack([T.metric(r["speed"],r["mask"]) for r in rows])
    rng = np.random.default_rng(T.SEED)
    np.savez_compressed(MODEL,x=[r["k"] for r in rows],y=[r["target"] for r in rows],group=groups,
                        metric=h,order=rng.permutation(len(rows)))
    files.append(MODEL)
    stats = dict(n=len(rows),cpu=cpu,labels=11*len(rows),demonstrations=sum(r["legal"][0] for r in rows),
                 legal=np.sum([r["legal"] for r in rows],axis=0).tolist(),mean_diag=h.mean(0).diagonal().tolist())
    _write(FIT,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},stats=stats))
    print(stats,flush=True)


def check():
    p = T.check()
    fit = _read(FIT)
    assert all(_hash(Path(k))==h for k,h in fit["pins"].items())
    return p


def run(part):
    p = check()
    g = p["games"][T.HELD[part]]
    f = T.ROOT/f'test-{g["index"]:02}.json.gz'
    if f.exists():
        assert _read(f)["fit"]==_hash(FIT)
        return
    with np.load(MODEL) as z:
        model = Model(z)
        assert set(z["group"]).isdisjoint(T.HELD)
    rows = []
    with T.S.C.speed.fast_court():
        T.fast.teacher.worker([part],"teacher")
        coach = T.fast.teacher.TEACHER
        start = process_time()
        for obs,t,j,k,path in T.examples(g):
            ref = T.fast.load_state(coach,obs,t)
            q = np.asarray(obs[t]["q"][:5])
            targets = np.tile(path,(len(ROLES),1,1))
            before = process_time()
            for i,role in enumerate(T.ROLES,1):
                targets[i,:T.N,:5] = q+model.query(k,role)
            elapsed = process_time()-before
            loss,ok,_,_,_ = coach.trial(targets,long=True)
            assert np.isfinite(loss).all()
            rmse = np.sqrt(np.mean((targets[:, :T.N,:5]-path[:T.N,:5])**2,axis=(1,2)))
            rows.append(dict(t=t,leg=j,prediction=elapsed,ok=ok.tolist(),loss=loss.tolist(),rmse=rmse.tolist()))
        _write(f,dict(fit=_hash(FIT),rows=rows,index=g["index"],cpu=process_time()-start))
        print(g["index"],len(rows),np.sum([r["ok"] for r in rows],axis=0),flush=True)


def report():
    check()
    rows,files,counts = [],[],[]
    cpu = 0.
    for i in T.HELD:
        f = T.ROOT/f'test-{i:02}.json.gz'
        z = _read(f)
        assert z["fit"]==_hash(FIT) and z["index"]==i
        rows.extend(z["rows"])
        files.append(_hash(f))
        counts.append(np.sum([r["ok"] for r in z["rows"]],axis=0).tolist())
        cpu += z["cpu"]
    ok = np.array([r["ok"] for r in rows])
    loss = np.clip([r["loss"] for r in rows],-5.,10.)
    rmse = np.array([r["rmse"] for r in rows])
    stats = {name:dict(legal=int(ok[:,i].sum()),cost=float(loss[:,i].mean()),rmse=float(rmse[:,i].mean()),
                       gained=int((ok[:,i]&~ok[:,1]).sum()),lost=int((ok[:,1]&~ok[:,i]).sum()))
             for i,name in enumerate(ROLES)}
    passed = bool(ok[:,2].mean()>=max(ok[:,1].mean(),ok[:,3].mean())+.03 and
                  sum(v[2]>v[1] for v in counts)>=3 and loss[:,2].mean()<loss[:,1].mean())
    print(len(rows),stats,counts,passed,flush=True)
    _write(T.ROOT/"summary.json",dict(fit=_hash(FIT),files=files,stats=stats,n=len(rows),counts=counts,
          passed=passed,cpu=cpu,read_ms=1000*sum(r["prediction"] for r in rows)/(3*len(rows))))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["fit","report","0","1","2","3"])
    v = ap.parse_args().mode
    fit() if v=="fit" else report() if v=="report" else run(int(v))
