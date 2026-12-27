"""CL1933. Reissue CL1916 films in the contact scorer with a passive face log."""
import ctypes as ct
import json
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
import numpy as np
import scipy.special
from . import contact_response_score as prior, movement_contrast as model, shaft_clock_score as io
from .contact_response_score import test, pair, films, ROLES, LAWS

ROOT = Path("artifacts/cl1933_movement_contrast")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "13e6e362b018a0e695d7caa79358b1c25da10c22f516655a6729ca599c082e44"
SOURCE = prior.ROOT/"continuation.json.gz"
RESULT = ROOT/"results.json.gz"


def tracker(tmp):
    source = pair.probe().split('extern "C" void impact')[0]
    for k,v in (("double* hits,int limit)", "double* hits,int limit,double* log)"),
                ("V next=base+n*flex;", """V next=base+n*flex;
                 int idx=2*(22*j+k-1);
                 log[idx]=(s.at+j+f)*(1./30);
                 log[idx+1]=next[2]*1000.;""")):
        assert source.count(k)==1
        source = source.replace(k,v)
    source += """
extern "C" void track(const double* params,const double* u,int len,double* hits,double* log){
    Setup s;
    __builtin_memcpy(&s,params,sizeof(Setup));
    simulate(s,u,len,hits,16,log);
}
"""
    path = Path(tmp)/"face.so"
    subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off","-shared","-fPIC",
                    "-x","c++","-","-o",str(path)],input=source,text=True,check=True)
    run = ct.CDLL(str(path)).track
    vec = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    run.argtypes = [vec,vec,ct.c_int,vec,vec]
    run.restype = None
    return run


def measure(track,sim,record,film,law,times):
    p = np.array(record["params"])
    settings = pair.fit.law.calibration(law,.62,2.,0.)
    config = np.r_[p,settings[1:]]
    config[109] = settings[0]
    assert len(config)==144
    u = np.array([t["issued"] for t in film["trace"][16:]])/(360./4096.)
    np.testing.assert_array_equal(u[:,1:4],record["pitch"])
    e = dict(p=[p],deadline=record["deadline"],setup=settings)
    a,b = pair.common.grade(sim,e,u[None])
    np.testing.assert_array_equal(a[:,0],record["shifts"])
    np.testing.assert_array_equal(b[:,0],record["upper"])
    hits,log = np.zeros((16,7)),np.zeros((len(u)*22,2))
    track(config,u,len(u),hits,log)
    np.testing.assert_allclose(hits[hits[:,3]>0,:5],record["hits"],rtol=0.,atol=1e-7)
    log = log[log[:,0]>0]
    assert np.all(np.diff(log[:,0])>0)
    if times[0]<log[0,0] or times[-1]>log[-1,0]:
        return None
    return np.interp(times,log[:,0],log[:,1])


def evaluate(track,sim,files):
    source = pair.read(SOURCE)["evidence"]
    offset = json.loads(prior.OFFSET.read_bytes())["mean"]
    weights = dict(rehearsal=np.array(test.old.policy("rehearsal")["phaseWeights"]),
                   mixed=np.array(test.weights()))
    rows = []
    roster = {(r["panel"],r["i"]):r for r in pair.read(test.RESULT)["rows"]}
    for law in LAWS:
        for i in range(24):
            if i%6==0:
                memory = model.Observer()
            r = roster[law,i]
            data = [io.load(test.path(i,k,law),files)[0] for k in ROLES]
            assert all(f["seed"]==r["seed"] for f in data)
            a,b = [prior.public(f,r[k]) for k,f in zip(ROLES,data,strict=True)]
            prior.same(a.prefix,b.prefix)
            np.testing.assert_array_equal(a.ready,b.ready)
            assert r["first_command"] is None or r["first_command"]>=r["start"]+a.prefix.req.index
            p = memory.forecast(a.prefix,a.ready,offset,weights)
            memory.update(a.complete)
            check = source[law+"_rehearsal"][i]["decision"]
            assert p and check
            v = check["speeds"]
            np.testing.assert_allclose(p["models"]["carry"]["speed"],v["other"]-v["policy"],atol=1.e-8)
            np.testing.assert_allclose(p["at"],check["times"]["adjusted"])
            z = [measure(track,sim,r[k],f,law,p["times"]) for k,f in zip(ROLES,data,strict=True)]
            valid = all(x is not None for x in z)
            second = [r[k]["hits"][1][3] for k in ROLES if len(r[k]["hits"])>=2]
            lead = 1000.*(min(second)-p["now"]) if second else None
            rows.append(dict(law=law,i=i,seed=r["seed"],forecast=p,z=z,
                             actual=model.windows(z[1]-z[0]) if valid else None,
                             lead=lead,expired=any(p["times"][-1]>=r[k]["deadline"] for k in ROLES),
                             late=lead is None or lead<=0.,after=p["ticks"][0]<=0.,
                             actors={k:{n:r[k][n] for n in ("n","high","floor","strong","shifts",
                                  "upper","motion","complete","deadline","hits")} for k in ROLES}))
    return rows


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    files = [PLAN,Path(__file__),test.RESULT,prior.OFFSET,SOURCE,*test.inputs(),
             *(Path(m.__file__) for m in (pair,pair.common,pair.fit.law,pair.fit.motor,
                     pair.fit.fork,model,model.actor,model.rates,prior,io))]
    holds = []
    for i in (24,25):
        for k in ROLES:
            f,_ = io.load(test.path(i,k,"constant"),files)
            assert model.actor.observe(f["trace"],f["detections"]) is None
            assert not any(t["started"] for t in f["trace"])
            holds.append([k,f["seed"]])
    with tempfile.TemporaryDirectory() as tmp,pair.runtime() as (_,sim):
        rows = evaluate(tracker(tmp),sim,files)
    io.save(RESULT,dict(rows=rows,holds=holds,pins=films.src.pins(files)))
    print(len(rows),len(holds),pair.cpu())


if __name__=="__main__":
    main()
