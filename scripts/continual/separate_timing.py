"""CL1890. Grader-only smoothness and feasibility search. No actor calls this."""
from pathlib import Path
import numpy as np

from . import short_flight_score as prior, short_lift as menu
from .short_flight_score import pair, films, sessions, replay

ROOT = Path("artifacts/cl1890_separate_timing")
RESULT = ROOT/"results.json.gz"
MODES = ("together","separate","energy")


def boost(p,first,extra=.080):
    """Alter initial vertical free flight, preserving position at reference arrival."""
    dt = first-p[107]/30
    if not dt>0 or extra<0:
        raise ValueError("Expected a future impact and nonnegative added height")
    v = p[120]-9.81*round(600*dt)/600
    delta = -np.sqrt(v*v+2*9.81*extra)-v
    q = p.copy()
    q[120] += delta
    q[117] -= dt*delta
    return q


def sample(rng,n):
    sign = np.where(rng.random((n,3,1))<.83,1,-1)
    limits = rng.integers(0,[6,8,8],(n,3,3))
    limits[:,:,1] += 1
    return np.concatenate([sign,limits],axis=2)


def requests(y,n):
    j = np.arange(n)[None,:,None]
    a,b,c = (p[:,None] for p in y[:,:,1:].cumsum(2).transpose(2,0,1))
    rate = 8*y[:,None,:,0]*np.where(j<a,1,np.where(j<b,-1,np.where(j<c,1,-1)))
    return np.where(j<18,rate,0)


def project(e,y):
    a,b,tape = e["r"]["start"],e["stop"],e["tape"]
    u = np.repeat(tape[None],len(y),axis=0)
    u[:,a:b,1:4] = menu.project(requests(y,b-a),e["x"],e["origin"],tape[a-2,1:4],tape[a-1,1:4])
    u[:,b:,1:4] = u[:,b-1:b,1:4]
    pair.common.validate(e,u)
    return u


def margin(h,deadline):
    v,z,r,t = h[:,1:4,:4].transpose(2,0,1)
    # Progress toward underpowered strikes and missing later strikes stays visible.
    alive = (t>0)&(t<deadline)
    m = np.where(alive,np.minimum(z*1000-45,120*(v-.05)),-60.-100*np.maximum(r-.076,0))
    return np.minimum.accumulate(m,axis=1)+.005*np.cumsum(m,axis=1)


def adapt(rng,pool,scores,epoch):
    groups = []
    for col in (0,1,2):
        order = np.argsort(-scores[:,col],kind="stable")
        _,first = np.unique(scores[order,col].round(4),return_index=True)
        groups.append(pool[order[np.sort(first)[:5]]])
    elite = np.concatenate(groups)
    q = elite[rng.integers(0,len(elite),52)].copy()
    mod = rng.random(q.shape)<.32
    scale = 2. if epoch<4 else 1.
    q[:,:,1:] += np.where(mod[:,:,1:],np.rint(rng.normal(0,scale,q[:,:,1:].shape)),0).astype(int)
    q[:,:,1:] = q[:,:,1:].clip(0,10)
    q[:,:,0] *= np.where(rng.random(q.shape[:2])<.04,-1,1)
    return np.concatenate([sample(rng,12),q])


def motion(e,film,play,u):
    a,b = e["r"]["start"],e["stop"]
    x = np.zeros((len(u),b-a,35))
    x[:,:,:2] = e["x"][:,:2]
    pos = u[:,a-1:b-1,1:4]
    v = pos-u[:,a-2:b-2,1:4]
    x[:,:,2::11] = u[:,a:b,1:4]-pos-.32*v+.1*(pos-e["origin"])
    ref,q = play(e["p"][0],e,x,np.repeat(e["state"][None],len(u),axis=0))
    np.testing.assert_array_equal(ref,u)
    return [replay.verifier.quality.movement(t,w,a,b,film) for t,w in zip(u,q,strict=True)]


def search(e,film,sim,play,mode):
    p = e["p"][0]
    rng = np.random.default_rng(1890000+film["seed"])
    y = sample(rng,64)
    cache = {}
    settings = {}
    for epoch in range(10):
        if mode=="together":
            y = np.repeat(y[:,:1],3,axis=1)
        candidates = project(e,y)
        new = {}
        for u,w in zip(candidates,y,strict=True):
            key = u[:,1:4].astype(np.int8).tobytes()
            if key not in cache:
                new[key] = u,w
        if new:
            hits = sim(p,np.stack([z[0] for z in new.values()]),e["setup"])
            for k,h in zip(new,hits,strict=True):
                cache[k] = h
                settings[k] = new[k]
        pool = np.array([w for u,w in settings.values()])
        scores = margin(np.stack(list(cache.values())),e["deadline"])
        y = adapt(rng,pool,scores,epoch)
    top = np.unique(np.argsort(-scores,axis=0,kind="stable")[:5])
    tapes = np.array([e["tape"],*[list(settings.values())[i][0] for i in top]])
    h = sim(p,tapes,e["setup"])
    n,z = pair.common.grade(sim,e,tapes)
    np.testing.assert_array_equal(n[6],menu.counts(h,e["deadline"])[0])
    costs = motion(e,film,play,tapes)
    selected = []
    for j,t in enumerate(tapes):
        selected.append(dict(setting=None if not j else pool[top[j-1]],hits=h[j,:4],phases=n[:,j],
                             high=z[:,j],motion=costs[j],n=n[6,j],floor=n[:,j].min(),strong=z[:,j].min()))
    all_hits = np.stack(list(cache.values()))
    power = menu.counts(all_hits,e["deadline"])[0]
    q = all_hits[:,1]
    ok = (q[:,0]>.05)&(q[:,3]>0)&(q[:,3]<e["deadline"])
    return dict(records=selected,unique=len(cache),max_n=max(n[6].max(),power.max()),
                first_rise_mm=q[ok,1].max(initial=0.)*1000)


def examples():
    data = pair.read(prior.RESULT)
    assert len(data["rows"])==24
    for rec in data["rows"]:
        i = rec["i"]
        f = prior.study.path(i,"online")
        r, = pair.read(f)
        assert rec["seed"]==r["seed"]
        p = np.asarray(rec["params"])
        with prior.study.config(i,"online"):
            e = pair.example(i,r,p,"active")
        e["state"] = np.asarray(rec["state"])
        yield rec,r,e


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),prior.RESULT,pair.run.CPP,
             *(Path(m.__file__) for m in (prior,prior.study,pair,pair.fit,pair.common,pair.fit.timing,
              pair.fit.law,pair.fit.motor,menu,replay.verifier.quality))]
    rows = []
    with pair.runtime() as (play,sim):
        for rec,r,e in examples():
            files.append(prior.study.path(rec["i"],"online"))
            p = e["p"][0]
            ref = menu.reference(e,r,p,sim,pair,prior.old)
            row = dict(seed=r["seed"],level=r["level"],base=ref)
            rows.append(row)
            if e["r"]["start"] is None:
                continue
            power = boost(p,ref["hits"][0,3])
            for k in MODES:
                trial = dict(e,p=[power]) if k=="energy" else e
                row[k] = search(trial,r,sim,play,k)
                baseline = row[k]["records"][0]
                if k=="energy":
                    np.testing.assert_allclose(baseline["hits"][0,2:5],ref["hits"][0,2:5],atol=1.e-8,rtol=0)
                else:
                    np.testing.assert_array_equal(baseline["phases"],rec["online"]["phases"])
            print(rec["seed"],round(pair.cpu(),2),[row[k]["max_n"] for k in MODES],flush=True)
    sessions.base.write(RESULT,dict(rows=rows,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
