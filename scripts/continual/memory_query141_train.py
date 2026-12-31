"""Train relative values and the reliability of a prior response, offline only."""
import json
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import shared_practice139 as source,memory_query141 as motor
from .shared_practice139 import study,delivery,PROFILES
from . import drift_read136,lift_bank123_memory

ROOT=Path("artifacts/cl2141_memory_query")
PLAN=ROOT/"PROTOCOL.md"
SEED=2141100
BATCH=144
TREES=64


def inputs(files):
    files.update({PLAN,Path(__file__),Path(motor.__file__),Path(drift_read136.__file__),
                    Path(lift_bank123_memory.__file__)})
    return source.inputs(files)


def cue(rows):
    ticks=np.flatnonzero(rows[:,0])
    if not len(ticks):
        return None
    j=int(ticks[0])
    if not j or not rows[j,1] or j+len(ticks)!=ticks[-1]+1:
        raise ValueError("invalid active span")
    _,_,h,v,x,dx,y,t=rows[j,:8]
    return motor.view(h,v,t-rows[j-1,7],j/30.-t,x,dx)


def observe(rows,k,first):
    if first is None:
        return None
    recorder=motor.Recorder(first,k)
    for i in np.flatnonzero(rows[:,0]):
        a=rows[i]
        fresh,h,v,x,dx,y,t=a[1:8]
        recorder.read(h,v,x,dx,y,t,fresh,a[8:11],a[11:14],a[14:17])
    return recorder.finish()


def utility(scores):
    # Only the offline teacher has access to these alternative outcomes.
    r=scores[...,1]
    value=(source.performance(scores)+1.9*(r>=2)+2.4*(r>=3)+.36*scores[...,3])
    return np.clip((value-value.mean(axis=0))/3.,-3.,3.)


def examples(seed,w,profile):
    data=study.draw(seed,16,6)
    scores,tapes,states=source.run(data,w,profile,True)
    assert not states.any()
    y=utility(scores)
    random=np.random.default_rng([seed,141])
    single=[]
    pairs=[]
    single_y=[]
    pair_y=[]
    previous=[[] for _ in range(16)]
    for j in range(6):
        pending=[]
        for i in range(16):
            first=cue(tapes[0,i,j])
            if first is None:
                continue
            target=y[:,i,j]
            single.append(first)
            single_y.append(target)
            # Balance same-condition links with links to a different setup.
            # The identity bit supervises the offline regressor only.
            other=(i+int(random.integers(1,16)))%16
            for p in (i,other):
                if previous[p]:
                    z=previous[p][int(random.integers(len(previous[p])))]
                    pairs.append(motor.features(first,z))
                    pair_y.append([*target,float(p==i)])
            k=int(random.integers(len(w)))
            assert cue(tapes[k,i,j])==first
            z=observe(tapes[k,i,j],k,first)
            if z is not None:
                pending.append((i,z))
        for i,z in pending:
            previous[i].append(z)
    return tuple(np.asarray(v) for v in (single,single_y,pairs,pair_y))


def trees(v,offset):
    assert offset[0]==0 and offset[-1]==len(v) and len(offset)==TREES+1
    return [v[i:j].tolist() for i,j in zip(offset,offset[1:])]


def fit_mapping(x,y,name,buffer):
    from sklearn.ensemble import ExtraTreesRegressor
    model=ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=20 if name=="solo" else 26,
            max_features=.70 if name=="solo" else .48,max_depth=14,random_state=SEED,n_jobs=1)
    model.fit(x,y)
    nodes=[]
    position=[0]
    for learner in model.estimators_:
        t=learner.tree_
        node=np.c_[t.feature,t.threshold,t.children_left,t.children_right,t.value[:,:,0]]
        position.append(position[-1]+len(node))
        nodes.append(node)
    v=np.vstack(nodes)
    played=trees(v,position)
    estimate=np.array([motor.forest(played,row) for row in x])
    np.testing.assert_allclose(estimate,model.predict(x),rtol=0.,atol=2.e-12)
    buffer.update({name:v,name+"_offset":np.array(position),name+"_n":len(x),
                   name+"_importance":model.feature_importances_})
    print(name,len(x),len(v),round(process_time(),2),flush=True)


def fit(name):
    import sklearn
    t=process_time()
    path=ROOT/f"policy-{name}.npz"
    if path.exists():
        raise FileExistsError(path)
    files=set()
    w=inputs(files)
    samples=[]
    for i in range(BATCH):
        samples.append(examples(SEED+i,w,PROFILES[name]))
        if (i+1)%24==0:
            print(name,i+1,round(process_time()-t,1),flush=True)
    x,y,u,v=map(np.concatenate,zip(*samples))
    data={}
    fit_mapping(x,y,"solo",data)
    fit_mapping(u,v,"pair",data)
    with path.open("xb") as f:
        np.savez_compressed(f,**data,pins=json.dumps(delivery.pins(files)),
                    version=sklearn.__version__,cpu=process_time()-t,w=w)


def load(name,files):
    path=ROOT/f"policy-{name}.npz"
    with np.load(path,allow_pickle=False) as f:
        signed=json.loads(str(f["pins"]))
        assert signed==delivery.pins(map(Path,signed))
        files.update({path,*map(Path,signed)})
        w=inputs(files)
        np.testing.assert_array_equal(w,f["w"])
        models=tuple(trees(f[k],f[k+"_offset"]) for k in ("solo","pair"))
        counts=[int(f[k+"_n"]) for k in ("solo","pair")]
        return w,models,float(f["cpu"]),counts


if __name__=="__main__":
    for key in sys.argv[1:]:
        fit(key)
