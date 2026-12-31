"""CL1995. Public early and teaching measurements from separated native games."""
from pathlib import Path
import json
import gzip
import numpy as np
from . import rival_symmetry as learner
from .rival_symmetry import legacy

ROOT=Path("artifacts/cl1995_rival_symmetry")
PLAN=ROOT/"PROTOCOL.md"
SOURCES={1970:"rival_games",1979:"rival_combined",1986:"rival_random",1987:"rival_settle"}
PRIOR=((1970,"early"),(1979,"high"),(1979,"joint"))
STREAMS=((1986,"original"),(1986,"high"),(1986,"frozen"),(1987,"settle"))


def read(path,files):
    files.add(path)
    return json.loads(gzip.decompress(path.read_bytes()))


def source(panel,role,files):
    if panel in (909,914):
        data=read(ROOT.parent/f"cl1962_rival_rgb/camera-{panel}.json.gz",files)
        for i,g in enumerate(data["games"]):
            for j,s in enumerate(g["rows"],1):
                yield (i,0,j),s["ball"][:5],s["blade"][:5],s["label"],None
        return
    folder=ROOT.parent/f"cl{panel}_{SOURCES[panel]}"
    for i in range(24):
        g=read(folder/f"{role}-{i}.json.gz",files)["game"]
        views=dict(g["samples"])
        offset=0
        for k,p in enumerate(g["points"]):
            end=offset+len(p["obs"])
            req=[u for u in g["requests"] if offset<=u["tick"]<end]
            for j,(a,b) in enumerate(zip(req,req[1:]),1):
                start=a["recovery"]+4
                assert offset<=start<start+4<b["tick"]
                obs=p["obs"][start-offset:start-offset+5]
                blade=[views.get(t) for t in range(start,start+5)]
                yield ((i,k,j),[o[1] for o in obs],blade,b["choice"]["f"],
                       p["placements"]["delivered"][j]["near_landed"])
            offset=end


def practice(files):
    files.update([Path(__file__),Path(learner.__file__),Path(legacy.__file__),PLAN])
    seen=set()
    old=[]
    added=[]
    examples=[]
    for panel,role in ((909,None),(914,None),*PRIOR):
        for _,ball,blade,y,_ in source(panel,role,files):
            b=legacy.basis(ball,blade)
            if b is None:
                continue
            if panel==909:
                old.append((b,y))
            if b.tobytes() in seen:
                continue
            seen.add(b.tobytes())
            added.append((b,y))
            pair=learner.describe(ball,blade)
            if pair is not None:
                examples.append((pair,y))
    return old,added,examples


def model(files):
    old,_,examples=practice(files)
    return legacy.fit(*zip(*old,strict=True)), learner.Learner(examples)


def test(rows,training):
    old,added,examples=training
    prior=legacy.fit(*zip(*old,strict=True))
    enlarged=legacy.fit(*zip(*added,strict=True))
    frozen=learner.Learner(examples)
    online=learner.Learner(examples)
    results=[]
    for n,(index,ball,blade,y,legal) in enumerate(rows):
        x=legacy.basis(ball,blade)
        base=legacy.predict(prior,x)
        new=legacy.predict(enlarged,x)
        q=learner.describe(ball,blade)
        other=learner.describe(ball,rows[n-1][2])
        def issue(player,features):
            return player.predict(features) if features is not None else base
        p=dict(original=base,enlarged=new,frozen=issue(frozen,q),
               online=issue(online,q),wrong=issue(frozen,other))
        results.append(dict(index=index,forecast={k:v.tolist() for k,v in p.items()},
                            label=y,legal=legal,updates=online.n,fallback=q is None))
        if q is not None:
            online.observe(q,y)
    return results


def stats(rows):
    def metrics(z):
        y=np.array([r["label"] for r in z])
        def one(kind):
            x=np.array([r["forecast"][kind] for r in z])
            high=y[:,1]>1.16
            above=x[:,1]>1.16
            return dict(n=len(y),side=int(np.sum(y[:,0]*x[:,0]>0)),
                        mae=np.abs(x-y).mean(axis=0).tolist(),
                        high=int(high.sum()),caught=int(np.sum(high&above)),
                        false=int(np.sum(~high&above)))
        return {k:one(k) for k in rows[0]["forecast"]}
    return dict(all=metrics(rows),endings=metrics([r for r in rows if not r["legal"]]))


def main():
    from hashlib import sha256
    from time import process_time
    t=process_time()
    files=set()
    train=practice(files)
    counts=list(map(len,train))
    print(counts)
    detail={}
    for panel,role in STREAMS:
        rows=test(list(source(panel,role,files)),train)
        results=stats(rows)
        detail[role]=dict(rows=rows,results=results)
        for name,report in results.items():
            print(role,name)
            for k,v in report.items():
                print(k,v["n"],v["side"],np.round(v["mae"][:3],3),v["caught"],v["high"],v["false"])
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    path=ROOT/"forecasts.json.gz"
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(dict(data=detail,counts=counts,pins=pins,cpu=process_time()-t),
                                          allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
