"""CL1907. Learn a phase-dependent rate field by independent elite searches."""
from pathlib import Path
import numpy as np
from . import phase_motor as actor, repeat_damping as exp, repeat_damping_report as prior
from . import short_flight_score as source, short_lift as menu, rim_authority_score as grade
from .repeat_damping import pair, films, sessions

ROOT = Path("artifacts/cl1907_phase_motor")
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"
turns = grade.prior.verifier.quality.fit.turns


def inputs():
    return [ROOT/"PROTOCOL.md",prior.RESULT,*(Path(m.__file__) for m in
            (actor,exp,prior,source,menu,grade,pair,pair.common,source.bench,grade.prior.verifier.quality)),
            Path(__file__),Path("scripts/continual/drive_loop.cpp")]


def examples(files, train):
    cache = pair.read(prior.RESULT)
    fit = source.bench.governor.screen.weights()
    for law in exp.LAWS:
        for i,rec in enumerate(cache["rows"][law][:24]):
            if (i%6<4) != train:
                continue
            path = exp.path(i,law)
            files.append(path)
            film, = pair.read(path)
            with exp.config(i,law):
                e = source.bench.prepare(i,film,np.array(rec["params"]),np.array(rec["state"]),
                                         exp.study.law("online"),fit)
                e["setup"] = pair.fit.law.calibration(law,.62,2.,0.)
            e["horizon"] = e["frames"][0]["choice"]["originalH"]
            yield law,i,film,e


def imitate(batch):
    rows, targets = [], []
    for _,_,_,e in batch:
        k,t = e["r"]["start"],e["stop"]
        b = np.array([r["rateReadout"]["body"] for r in e["frames"]])
        f = actor.features(t-k,e["horizon"])
        z = ((b-.45)/.32).clip(-1.5,1.5)
        common = np.repeat(f,3,axis=0)
        rows.append(np.c_[common,common*z.reshape(-1,1)])
        targets.append(np.diff(e["tape"][k-1:t,1:4],axis=0).reshape(-1))
    x = np.concatenate(rows)
    return np.r_[np.linalg.solve(x.T@x+2*np.eye(20), x.T@np.concatenate(targets)),0.]


def roughness(a):
    v = np.diff(a,axis=1)*30
    m = (abs(v)>3.).any(2)
    def rms(x, mask):
        return np.sqrt((np.sum(x*x,axis=2)*mask).sum(1)/np.maximum(1,mask.sum(1)))
    speed = rms(v,m)
    j = rms(np.diff(v,n=2,axis=1)*900,m[:,:-2]|m[:,1:-1]|m[:,2:])
    return speed,j/np.maximum(1.e-6,speed)


def metrics(e,q,u,film):
    k,t = e["r"]["start"]-1,e["stop"]+1
    actual = np.repeat(np.array([r["measured"] for r in film["trace"][16:]])[None,k:t],len(q),axis=0)
    actual[:,:,1:4] = q[:,k:t]
    speed,jerk = roughness(actual)
    return np.array([turns(actual),turns(u[:,k:t]*(360./4096.)),speed,jerk])


def reward(h,deadline):
    n = menu.counts(h,deadline)[0]
    v,z,_,t = np.moveaxis(h[:,1:4,:4],-1,0)
    margin = np.minimum((z-.045)/.025,(v-.05)/.15).clip(-1,1)
    margin = np.where((t>0)&(t<deadline),margin,-1)
    m = np.minimum.accumulate(margin,axis=1)
    score = (n>0)*2.6+(n>=2)*1.+(n>=3)*.75+.19*m[:,0]+.4*m[:,1]+.12*m[:,2]
    return np.array([score,n,n>0])


def assess(batch,play,sim,w,shift):
    total = []
    for _,_,film,e in batch:
        p, = e["p"]
        x = actor.rates(e["x"],e["horizon"],w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),axis=0))
        pair.common.validate(e,u)
        h = sim(pair.fit.timing.desynchronize(p,shift),u,e["setup"])
        total.append(np.vstack((reward(h,e["deadline"]),metrics(e,q,u,film))))
    return np.mean(total,axis=0)


def objective(a,base):
    r,n,openings,measured,issued,speed,jerk = a
    change = abs(speed/base[2]-1)
    return (r-.09*measured-.055*issued-.35*jerk/base[3]-.85*np.maximum(0.,change-.025)
            -1.8*np.maximum(0.,change-.05))


def learn(batch,play,sim,seed,mean):
    rng = np.random.default_rng(seed)
    base = np.mean([metrics(e,np.array([[r["measured"][1:4] for r in f["trace"][16:]]]),
                            e["tape"][None],f) for _,_,f,e in batch],axis=0)[:,0]
    scales = np.r_[np.full(10,5.),np.full(10,2.),1.6]
    std = scales.copy()
    traces = []
    for j in range(27):
        samples = np.vstack((mean,mean+rng.normal(size=(47,len(mean)))*std))
        samples = samples.clip(-18.,18.)
        a = assess(batch,play,sim,samples,(0,-4,4)[j%3])
        loss = objective(a,base)
        elite = samples[np.argsort(-loss)[:9]]
        mean = .85*elite.mean(0)+.15*mean
        std = np.maximum(.035*scales,.72*elite.std(0)+.28*std)
        k = int(np.argmax(loss))
        traces.append(dict(w=samples[k],best=a[:,k],score=loss[k]))
        if j%6==0:
            print(seed,j,a[:,k].round(3),round(pair.cpu(),1),flush=True)
    finalists = np.vstack([r["w"] for r in traces]+[mean])
    scores = np.mean([assess(batch,play,sim,finalists,k) for k in (-6,-3,0,3,6)],0)
    fitness = objective(scores,base)
    k = int(np.argmax(fitness))
    return dict(w=finalists[k],stats=scores[:,k],score=fitness[k],base=base,traces=traces,seed=seed)


def main():
    paths = inputs()
    batch = list(examples(paths,True))
    assert len(batch)==32
    with pair.runtime() as (play,sim):
        results = {k:learn(batch,play,sim,190710+j,w) for j,(k,w) in
                   enumerate((("imitate",imitate(batch)),("zero",np.zeros(actor.SIZE))))}
    selected = max(results,key=lambda k:results[k]["score"])
    sessions.base.write(MODEL,dict(results=results,selected=selected,cpu=pair.cpu(),pins=films.src.pins(paths)))
    print(selected,results[selected]["stats"],pair.cpu())


if __name__=="__main__":
    main()
