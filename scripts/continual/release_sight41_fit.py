"""CL2041. Installation-separated ridge fits, no action selection or device link."""
from pathlib import Path
from hashlib import sha256
from time import process_time
import numpy as np

from . import release_sight41_score as learner, release_sight41_scene as scene
from .release_sight41_scene import N,ROOT,archive,POSITIVE,STAGES

LOCK = ROOT/"inputs.sha256"
FILE = ROOT/"readouts.json.gz"


def cases(stage):
    rows = []
    for i in range(N):
        data = archive.load(ROOT/f"{stage}-{i}.json.gz")
        assert data["source"]==scene.source_hash() and data["i"]==i and data["stage"]==stage
        assert tuple(data["trials"])==STAGES[stage]
        rows.append(data)
    return rows


def table(rows,mode):
    x,y,g,weight,at,dt,source = [],[],[],[],[],[],[]
    for i,entry in enumerate(rows):
        for j,(key,motion) in enumerate(entry["trials"].items()):
            assert key!="line"
            points = [r for r in motion["rows"] if learner.candidate(r["evidence"])]
            for r in points:
                x.append(learner.vector(r["evidence"]["pair"],mode))
                y.append(1. if key in POSITIVE else -1.)
                g.append(i)
                at.append(i*len(STAGES["develop"])+j)
                dt.append((motion["first"] or 0.)-r["time"])
                weight.append(1./len(points))
                source.append([i,key,r["time"]])
    return (*map(np.array,(x,y,g,at,dt,weight)),source)


def solve(k,y,weight,regularization):
    balanced = weight.copy()
    for sign in (-1.,1.):
        idx = y==sign
        balanced[idx] *= .5*len(y)/weight[idx].sum()
    return np.linalg.solve(k+np.diag(regularization/balanced),y)


def choose(values,at,dt,y):
    # Higher score means more apparent separation. Threshold is open.
    largest = float(values[y<0].max())
    alternatives = np.unique([max(largest,t) for t in (0.,.1,.2,.3,.4,.5,largest+.035)])
    records = []
    for t in alternatives:
        ok = values>t
        kept = np.flatnonzero(ok)
        selected = kept[np.unique(at[kept],return_index=True)[1]]
        assert (y[selected]>0).all()
        gain = int((dt[selected]>0).sum())
        earlier = np.maximum(0.,dt[selected]).sum()
        records.append(dict(threshold=t,timely=gain,early=earlier,margin=t-largest,observed=len(selected)))
    return max(records,key=lambda d:(d["timely"],d["early"],d["margin"]))


def fit(rows,mode):
    x,y,g,at,dt,weight,source = table(rows,mode)
    choices = []
    for width in (0.,.7,1.4,2.8):
        k = learner.kernel(x,x,width)
        for lam in (.03,.3,3.):
            scores = np.empty(len(x))
            for i in range(N):
                train = g!=i
                w = solve(k[train][:,train],y[train],weight[train],lam)
                scores[~train] = k[~train][:,train]@w
            found = choose(scores,at,dt,y)
            choices.append(dict(found,width=width,regularization=lam,scores=scores))
    best = max(choices,key=lambda d:(d["timely"],d["early"],d["margin"]))
    width,lam = best["width"],best["regularization"]
    weights = solve(learner.kernel(x,x,width),y,weight,lam)
    spec = dict(mode=mode,width=width,sites=x,weights=weights,threshold=best["threshold"])
    print(mode,len(x),sum(y>0),{k:v for k,v in best.items() if k!="scores"},flush=True)
    return dict(spec=spec,choices=choices,source=source,best=best,labels=y)


def inputs():
    files = {Path(f).resolve().relative_to(Path.cwd()) for f in scene.setup.sources()}
    files.update(Path(m.__file__).resolve().relative_to(Path.cwd()) for m in (
        scene,scene.public,scene.public.legacy,scene.public.arc,scene.retreat,scene.old,scene.review,learner))
    files.update((Path(__file__).resolve().relative_to(Path.cwd()),ROOT/"PROTOCOL.md",ROOT/"FIT.md",FILE,
                  scene.old.PATH,scene.setup.delivery.fit.FIT))
    files.update(ROOT/f"develop-{i}.json.gz" for i in range(N))
    files.update(scene.setup.path(i,"mjpg") for i in range(N))
    return "".join(f"{sha256(source.read_bytes()).hexdigest()}  {source}\n" for source in sorted(files))


def main():
    start = process_time()
    rows = cases("develop")
    models = {mode:fit(rows,mode) for mode in ("both","side","wrist")}
    archive.save(FILE,dict(models=models,cpu=process_time()-start))
    with LOCK.open("x") as f:
        f.write(inputs())


if __name__=="__main__":
    main()
