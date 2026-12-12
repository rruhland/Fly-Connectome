"""Improve a single direct policy on both halves of a stroke by paired reward perturbations."""
import os,sys
from pathlib import Path
from time import process_time
from multiprocessing import get_context

import numpy as np
from . import tt671_report as old
from .tt4_transfer_trial import _read,_write,_hash

M = old.T
R,L,D,T,F = M.R,M.L,M.D,M.T,M.F
ROOT = Path("artifacts/tt672_whole_policy")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"prior.npz"
SLICES = (slice(0,5),slice(5,10),slice(10,20))
RADIUS = (.36,.26,.19)
SEED = 672153
PAIRS = 4


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    rows,files = old.collect()
    assert not _read(M.ROOT/"summary.json")["advance"]
    files.extend([Path(__file__),Path(M.__file__),Path(R.__file__),Path(L.__file__),L.BANK,M.donors.BANK,
                  M.PLAN,M.ROOT/"summary.json",R.PLAN,R.ROOT/"summary.json",Path(T.__file__),F.CPP])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="On 148 TT568 practice arrivals optimize a shared direct feedback law, with no choice among "
               "TT671 actions. Begin at the TT669 earlier skill. Evaluate each entire on-policy movement "
               "and four antithetic pairs of actions sampled jointly over 20 ticks from leave-game-out "
               "teacher residuals. Three cycles of policy improvement. Fit the signed movement changes "
               "weighted by paired reward differences to the unperturbed policy's public observations "
               "at cue, +5, +10. Include the five instantaneous drive errors as feedback features. "
               "Always run the induced arm through +10 without tethering to measured later posture. "
               "Compare training results with the same perturbations and shuffled reward signs fitted "
               "at the first cycle. Practice in isolated public rehearsal only.",
        gate="Stop after two cycles if no improvement in either legal count or total reward over the prior. "
             "To proceed to separate TT571 games require >=136 legal, >=94 predicted setups >=1m, "
             "and a reward increase over both prior and sign control on 148 TT568. Only the last cycle "
             "can advance. To warrant native checks on transfer require >=95% legal and >=5 net gains "
             "over the earlier skill, beating TT553 preparation with TT655 finish. No qualification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    check()
    start = process_time()
    with np.load(L.BANK) as z,np.load(M.donors.BANK) as f:
        x,y,group = z["x"],z["y"],f["group"]
    e = np.empty_like(y)
    for g in np.unique(group):
        use = group!=g
        for i,sl in enumerate((slice(25),slice(25,50),slice(50,100))):
            head = D.E.T.J.Prior(x[use,i],y[use,sl])
            e[~use,sl] = y[~use,sl]-np.stack([head.predict(k) for k in x[~use,i]])
    std = np.maximum(x.std(0),.2)
    cov = np.cov(e.T)
    factor = np.linalg.cholesky(cov+1.e-8*np.eye(len(cov)))
    np.savez_compressed(MODEL,factor=factor,center=x.mean(0),scale=std)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),cpu=process_time()-start))


def noise(factor,cycle,i):
    rng = np.random.default_rng([SEED,cycle,i])
    z = rng.normal(size=(PAIRS,100))@factor.T
    return RADIUS[cycle]*z.reshape(PAIRS,20,5)


def reward(y):
    loss,paid,place = np.moveaxis(np.asarray(y),-1,0)
    return np.where(paid,1.+.35*np.clip(place/1.25,0.,1.)-.035*np.clip(loss+3.,0.,6.),
                    -.02*np.clip(loss-5.,0.,15.))


def feature(x,center,scale,error):
    return np.r_[1.,np.clip((x-center)/scale,-3.,3.),np.clip(error,-1.5,1.5)]


def update(features,changes,grades,shuffle=False):
    # Antithetic differences cancel the baseline. The sign control scrambles the better direction.
    d = reward(grades[:,1:1+PAIRS])-reward(grades[:,1+PAIRS:])
    if shuffle:
        d *= np.random.default_rng(SEED).choice([-1.,1.],size=d.shape)
    w = d/np.maximum(.28,np.abs(d).sum(1,keepdims=True))
    target = np.einsum("ij,ijtl->itl",w,changes)
    result = np.zeros((12,20,5))
    for i,sl in enumerate(SLICES):
        x = features[:,i]
        correction = target[:,sl].reshape(len(x),-1)
        step = np.linalg.solve(x.T@x+.15*len(x)*np.eye(x.shape[1]),x.T@correction)
        result[:,sl] = step.reshape(12,-1,5)
    return result


class Policy:
    def __init__(self):
        assert _read(ROOT/"fit.json")["model"]==_hash(MODEL)
        with np.load(MODEL) as f,np.load(L.BANK) as z:
            self.center,self.scale,self.factor = f["center"],f["scale"],f["factor"]
            self.heads = [D.E.T.J.Prior(z["x"][:,i],v) for i,v in enumerate(np.split(z["y"],[25,50],axis=1))]
            self.k,self.gain = z["k"],z["gain"]

    def observe(self,n,x):
        k = L.key(x)
        return k,self.heads[n].predict(k).reshape(-1,5)

    def drive(self,n,obs,q,prev,ref,theta):
        k,base = obs
        gain = self.k[n*5] if n<2 else self.gain
        x = feature(k,self.center[n],self.scale[n],base[0]-gain@L.B.body(q,prev,ref))
        return x,base+np.einsum("i,ijk->jk",x,theta[:,SLICES[n]])


def trial(grader,h,obs,actor,theta,delta,limits):
    states = []
    def command(i,x,q,prev,ref):
        if i%5==0:
            feat,command.d = actor.drive(i//5,obs[i//5],q,prev,ref,theta)
            states.append(feat)
        y = command.d[i%5]+delta[i]
        return np.r_[np.clip(y-actor.k[i]@L.B.body(q,prev,ref),-.8,.8),0.]
    q,prev,ref = R.prepare(grader,h,limits,command)
    feat,d = actor.drive(2,obs[2],q,prev,ref,theta)
    states.append(feat)
    y = T.grade(grader,(d+delta[10:])[None],actor.gain,q,prev,ref,limits[0])[0]
    return np.array(states),y


def worker(task):
    part,mode,cycle,cohorts,rows = task
    os.sched_setaffinity(0,{part})
    actor,limits = Policy(),D.prior.limits()
    F.compiled()
    out = []
    with D.E.grade_environment() as grader:
        for i,h in rows:
            start = process_time()
            obs = [actor.observe(n,h[R.ONSET+t]["x"]) for n,t in enumerate(L.CLOCKS)]
            arms = {}
            for role,theta in cohorts.items():
                delta = np.zeros((1,20,5))
                if mode=="practice" and cycle<len(RADIUS) and role=="pupil":
                    a = noise(actor.factor,cycle,i)
                    delta = np.concatenate([delta,a,-a])
                results = [trial(grader,h,obs,actor,theta,v,limits) for v in delta]
                arms[role] = dict(grade=[v[1].tolist() for v in results],features=results[0][0].tolist())
            out.append(dict(i=i,arms=arms,cpu=process_time()-start))
    return out


def stats(y):
    return dict(legal=int(y[:,1].sum()),high=int((y[:,2]>=1.).sum()),reward=float(reward(y).mean()))


def stage(pool,mode,cycle,cohorts,rows):
    f = ROOT/f"{mode}-{cycle}.json.gz"
    theta = {k:v.tolist() for k,v in cohorts.items()}
    if f.exists():
        record = _read(f)
        assert record["protocol"]==_hash(PLAN) and record["theta"]==theta
        return record
    tasks = [(p,mode,cycle,cohorts,rows[p::4]) for p in range(4)]
    outcomes = sorted(sum(pool.map(worker,tasks),[]),key=lambda r:r["i"])
    assert [v["i"] for v in outcomes]==list(range(len(rows)))
    summary = {role:stats(np.array([v["arms"][role]["grade"][0] for v in outcomes])) for role in cohorts}
    result = dict(protocol=_hash(PLAN),summary=summary,theta=theta,rows=outcomes,cpu=sum(v["cpu"] for v in outcomes))
    _write(f,result)
    return result


def practice():
    check()
    actor = Policy()
    earlier,_ = old.collect()
    rows = [(i,r["history"][:D.T.WINDOW+1]) for i,r in enumerate(D.prior.records("practice"))]
    assert len(rows)==148
    theta = np.zeros((12,20,5))
    snapshots = []
    with get_context("fork").Pool(4) as pool:
        for cycle in range(len(RADIUS)+1):
            cohorts = dict(pupil=theta)
            if cycle==1:
                cohorts["sign_control"] = control
            result = stage(pool,"practice",cycle,cohorts,rows)
            print(cycle,result["summary"],result["cpu"],flush=True)
            arm = [r["arms"]["pupil"] for r in result["rows"]]
            grades = np.array([v["grade"] for v in arm])
            if not cycle:
                np.testing.assert_allclose(grades[:,0],[v["grades"][1][0] for v in earlier],atol=1.e-8,rtol=0)
            snapshots.append(result["summary"])
            a,b = snapshots[0]["pupil"],snapshots[-1]["pupil"]
            if cycle==len(RADIUS) or (cycle==2 and b["legal"]<=a["legal"] and b["reward"]<=a["reward"]):
                break
            x = np.array([v["features"] for v in arm])
            changes = np.stack([noise(actor.factor,cycle,i) for i,_ in rows])
            if not cycle:
                control = update(x,changes,grades,True)
            theta = theta+update(x,changes,grades)
    advance = (cycle==len(RADIUS) and b["legal"]>=136 and b["high"]>=94 and
               b["reward"]>max(a["reward"],snapshots[1]["sign_control"]["reward"]))
    files = [ROOT/f"practice-{i}.json.gz" for i in range(cycle+1)]
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),advance=advance,cycles=snapshots,
            files={f.name:_hash(f) for f in files},cpu=sum(_read(f)["cpu"] for f in files)))
    print(advance,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    else:
        practice()
