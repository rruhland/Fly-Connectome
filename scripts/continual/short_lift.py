"""CL1885. Evaluator-only transfer of earlier pitch increments to short flights."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
from time import sleep, monotonic

import numpy as np


ROOT = Path("artifacts/cl1885_short_lift")
LOCK = "2bac3bd9d892603da3102557e56b777bf2746299b643eba04e3c24d2b40bbdbd"
STEP = 360./4096
OFFSETS = (0, -2, 2)
CUTS = ("start", "first", "second")


def increments(tape, start, stop):
    return np.diff(tape[start-1:stop,1:4],axis=0)


def shifted(v, length):
    """Positive offsets delay. Missing leading or trailing samples request zero rate."""
    return np.stack([np.pad(v,((2, length+2),(0,0)))[2-d:2-d+length] for d in OFFSETS])


def project(rates, x, origin, previous, last):
    """Issue through the target's CL1608 clipping rules. All rates in counts per read."""
    y = np.empty_like(rates, dtype=float)
    pos = np.broadcast_to(last-origin, rates.shape[::2]).copy()
    v = np.broadcast_to(last-previous, pos.shape)
    def room(s):
        return np.minimum(s,np.floor((s+4)/2))
    for t,(limit,age) in enumerate(x[:,:2]):
        cap = 4. if age>.120-1/30 else 8.
        lo = np.maximum(np.maximum(-cap,v-limit),-room(34+pos+np.minimum(0,origin)))
        hi = np.minimum(np.minimum(cap,v+limit),room(34-pos-np.maximum(0,origin)))
        assert np.all(lo<=hi)
        v = np.clip(rates[:,t],lo,hi)
        pos += v
        y[:,t] = origin+pos
    return y


def cues(e):
    start = e["r"]["start"]
    return [start, *(next((start+j for j,f in enumerate(e["frames"])
                           if f["effect"]["n"]>=k),None) for k in (1,2))]


def options(e, library):
    start, stop, tape = e["r"]["start"], e["stop"], e["tape"]
    own = increments(tape,start,stop)
    menu = np.concatenate([shifted(v,stop-start) for v in (own,*library)])
    rows, indices = [tape[None]], {}
    for name, cut in zip(CUTS,cues(e),strict=True):
        if cut is None:
            indices[name] = None
            continue
        q = np.repeat(tape[None],len(menu),axis=0)
        t = cut-start
        q[:,cut:stop,1:4] = project(menu[:,t:],e["x"][t:],e["origin"],
                                   tape[cut-2,1:4],tape[cut-1,1:4])
        q[:,stop:,1:4] = q[:,stop-1:stop,1:4]
        np.testing.assert_array_equal(q[0],tape)
        indices[name] = (len(rows)-1)*len(menu)+1
        rows.append(q)
    return np.concatenate(rows), indices, len(menu)


def counts(h,deadline,mm=45):
    v,z,_,t = np.moveaxis(h[:,1:,:4],-1,0)
    live = (t>0)&(t<deadline)
    high, fast = live&(z>=mm/1000), live&(v>.05)
    n = (high&fast).cumprod(1).sum(1)
    return n, high[:,:2].all(1), fast[:,:2].all(1), high[:,0]&fast[:,:2].all(1)


def cause(h, deadline):
    for j in (1,2):
        v,z,_,t = h[j,:4]
        if not t:
            return [j,"absent"]
        if t>=deadline:
            return [j,"expired"]
        if v<=.05 or z<.045:
            return [j,"both" if v<=.05 and z<.045 else "speed" if v<=.05 else "rise"]
    return [None,"pair"]


def library_files(bank, pair, files):
    saved = pair.read(bank.BANK)
    files.extend([Path(bank.__file__), bank.BANK])
    assert len(saved["records"])==120
    lib, ids, skipped = [], [], []
    for d in saved["records"]:
        p = Path(d["file"])
        assert sha256(p.read_bytes()).hexdigest()==saved["pins"][str(p)]
        files.append(p)
        r, = pair.read(p)
        assert r["seed"]==d["seed"]
        trace = r["trace"][16:]
        start = next((i for i,t in enumerate(trace) if t["started"]),None)
        if start is None:
            skipped.append(d["seed"])
            continue
        stop = next((i for i,t in enumerate(trace) if t["stopped"]),len(trace))
        q = np.array([t["issued"] for t in trace])/STEP
        assert np.array_equal(q,np.rint(q))
        lib.append(increments(q,start,stop))
        ids.append(d["seed"])
    return lib,ids,skipped


def reference(e,film,p,sim,pair,old):
    q = e["tape"][None]
    pair.common.validate(e,q)
    h = sim(p,q,e["setup"])[0]
    np.testing.assert_allclose(h[h[:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),
                               atol=1.e-7,rtol=0)
    n, high = pair.common.grade(sim,e,q)
    assert n[6,0]==old.check.count(film,45) and high[6,0]==old.check.count(film,50)
    return dict(n=n[6,0],floor=n[:,0].min(),high=high[6,0],strong=high[:,0].min(),
                failure=cause(h,e["deadline"]),hits=h[:3,:5])


def experiment(e, p, library, pair, sim):
    commands, starts, width = options(e,library)
    pair.common.validate(e,commands)
    # Duplicates share a physics evaluation only. Preserve all named donor assignments.
    unique, index = np.unique(commands,axis=0,return_inverse=True)
    index = index.reshape(-1)
    h = sim(p,unique,e["setup"])
    deadline = e["deadline"]
    n, rises, fast, eligible = counts(h,deadline)
    high = counts(h,deadline,50)[0]
    witness = np.flatnonzero(n>=2)
    floors, strong = np.zeros_like(n), np.zeros_like(high)
    if len(witness):
        v, z = pair.common.grade(sim,e,unique[witness])
        np.testing.assert_array_equal(v[6],n[witness])
        np.testing.assert_array_equal(z[6],high[witness])
        floors[witness] = v.min(0)
        strong[witness] = z.min(0)
    batches = {}
    for name, at in starts.items():
        if at is None:
            batches[name] = None
            continue
        cut = cues(e)[CUTS.index(name)]
        ids = index[at:at+width]
        for j in (1,2):
            t = h[index[0],j,3]
            if t>0 and t<=(cut+1)/30-1.e-9:
                np.testing.assert_allclose(h[ids,j,:5],np.tile(h[index[0],j,:5],(width,1)),atol=1.e-7,rtol=0)
        both = ids[eligible[ids]]
        pair_ids = np.flatnonzero(n[ids]>=2)
        batches[name] = dict(
            powers=n[ids], high=high[ids], pair_rises=rises[ids], pair_speeds=fast[ids],
            conditional=eligible[ids], hits=h[ids,:3,:5], unique=len(np.unique(ids)),
            conditional_max=float(h[both,2,1].max()) if len(both) else None,
            witnesses=pair_ids, floors=floors[ids[pair_ids]], strong=strong[ids[pair_ids]])
    return batches


def fetch(study, i, files):
    out = []
    for role in study.ROLES:
        path = study.path(i,role)
        cost = path.with_name("cost-"+path.name.removesuffix(".gz"))
        end = monotonic()+120
        while not cost.exists() or not cost.read_bytes().endswith(b"\n"):
            if monotonic()>end:
                raise FileNotFoundError(cost)
            sleep(.5)
        files.extend([path,cost])
        r, = study.pair.read(path)
        assert r["seed"]==study.FIRST+i
        out.append(r)
    assert out[0]["prefix"]==out[1]["prefix"]
    return out


def main():
    from . import short_flight as study, rim_authority_setup as bank
    pair, old = study.pair, study.old.old
    plan = ROOT/"PROTOCOL.md"
    assert sha256(plan.read_bytes()).hexdigest()==LOCK
    files = [plan,Path(__file__),*study.inputs(),pair.run.CPP,*(Path(v.__file__) for v in
             (study, old, pair, pair.fit, pair.fit.timing,pair.fit.law,pair.common,old.films,old.archive.sim))]
    lib, ids, skipped = library_files(bank,pair,files)
    rows, holds = [], []
    constants = old.archive.sim.constants()
    with pair.runtime() as (_,sim):
        for i in range(28):
            a,b = fetch(study,i,files)
            if i>=24:
                assert all(t["level"] is None and not any(f["started"] for f in t["trace"]) for t in (a,b))
                holds.append(a["seed"])
                continue
            with study.config(i,"online"):
                p = old.mechanics(i,a,constants)
                e,f = (pair.example(i,r,p,"active") for r in (a,b))
            row = dict(i=i,seed=a["seed"],level=a["level"],band=(5-i//4 if i%4==2 else i//4),
                       cues=[None if z is None else z+1 for z in cues(e)],stop=e["stop"]+1,
                       online=reference(e,a,p,sim,pair,old),fixed=reference(f,b,p,sim,pair,old))
            if e["r"]["start"] is not None:
                row["batches"] = experiment(e,p,lib,pair,sim)
            rows.append(row)
            print(i,round(pair.cpu(),2),row["online"]["n"],
                  [None if not v else len(v["witnesses"]) for v in row.get("batches",{}).values()],flush=True)
    data = dict(rows=rows,holds=holds,library=ids,skipped=skipped,offsets=OFFSETS,
                pins=study.films.src.pins(files),cpu=pair.cpu())
    raw = json.dumps(data,allow_nan=False,default=lambda v:v.tolist(),separators=(",",":")).encode()
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(raw,mtime=0))


if __name__=="__main__":
    main()
