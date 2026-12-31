"""Transfer from practice outcomes to a prediction made at the first reversal."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import lift_bank123_screen as screen,lift_bank123_memory as memory
from .lift_bank123_screen import ROOT,source,delivery,train,NAMES,crossed
from .lift_bank123_memory import OPTIONS,WIDTH,INPUTS

PLAN=ROOT/"LESSONS.md"
FIT=ROOT/"reuse.npz"
SEED=2123700
BATCH=128


def material():
    return {PLAN,Path(__file__),Path(screen.__file__),Path(memory.__file__)}


def describe(rows):
    # Only public optical and joint evidence. The first proposal is already
    # too late to choose the policy. Do not read the proposal or result.
    active=np.flatnonzero(rows[:,0])
    if not len(active):
        return None,None
    j=int(active[0])
    if not j or not rows[j,1] or j+len(active)!=active[-1]+1:
        raise ValueError("invalid public sequence")
    _,_,h,v,x,dx,_,t=rows[j,:8]
    cue=memory.view(h,v,t-rows[j-1,7],j/30.-t,x,dx)
    agent=memory.Exposure(cue)
    for row in rows[j:j+len(active)]:
        _,fresh,h,v,_,_,y,t=row[:8]
        agent.read(h,v,y,t,fresh,row[8:11],row[11:14],row[14:17])
    return cue,agent.lesson()


def samples(d,w):
    x,u,m=source.fast.run(d,w,"frozen",trace=True)
    assert not m.any()
    np.testing.assert_array_equal(x[...,13],np.broadcast_to(x[0,...,13],x[...,13].shape))
    # Because all offers start centered here, the frozen actuators have no
    # effects between drops. Separate alternatives change future observations
    # inside the drop. Pass only the chosen lesson to the next decision.
    contexts=[]
    lessons=[]
    rough=np.zeros((*u.shape[:3],3))
    for a,tape in enumerate(u):
        now=[]
        then=[]
        for i,room in enumerate(tape):
            current=[]
            later=[]
            for j,rows in enumerate(room):
                cue,lesson=describe(rows)
                current.append(cue)
                later.append(lesson)
                # encoder jerk, movement energy and absolute rate
                v=rows[:,11:14]
                rough[a,i,j]=np.sum(np.diff(v,2,axis=0)**2),np.sum(v*v),np.abs(v).sum()
            now.append(current)
            then.append(later)
        contexts.append(now)
        lessons.append(then)
    assert all(now==contexts[0] for now in contexts[1:])
    return x,contexts[0],lessons,rough


def advantage(x):
    win=x[...,1]
    z=(1.75*(win>=1)+2.45*(win>=2)+4.8*(win>=3)+
        1.9*np.clip(win-3.,0.,4.)+.32*np.minimum(x[...,2],4.)+.27*np.minimum(x[...,3],4.)
       +.12*train.value(x))
    return z-z.mean(axis=0)


def dataset(seed,d,w):
    rng=np.random.default_rng([seed,99])
    x,cues,lessons,rough=samples(d,w)
    y=advantage(x)
    rows=[]
    target=[]
    for i,room in enumerate(cues):
        agent=memory.Memory()
        for j,cue in enumerate(room):
            if cue is None:
                continue
            inputs=agent.info(cue)
            rows.append(inputs)
            target.append(y[:,i,j])
            if agent.count and rng.random()<.26:
                rows.append(memory.Memory().info(cue))
                target.append(y[:,i,j])
            # Place each label only after extracting the current features.
            chosen=rng.integers(OPTIONS)
            agent.add(lessons[chosen][i][j])
    return np.asarray(rows),np.asarray(target)


def study(w):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    rows=[]
    answers=[]
    for g in range(BATCH):
        seed=SEED+g
        d=crossed(seed,test=False,stress=g%4==0)
        a,u=dataset(seed,d,w)
        rows.append(a)
        answers.append(u)
        if g%16==15:
            print(g+1,len(a),round(process_time(),2),flush=True)
    x=np.concatenate(rows)
    y=np.concatenate(answers)
    tree=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=22,max_features=.72,max_depth=13,
           random_state=SEED,n_jobs=1)
    tree.fit(x,y)
    nodes=[]
    places=[0]
    for t in tree.estimators_:
        k=t.tree_
        nodes.append(np.c_[k.feature,k.threshold,k.children_left,k.children_right,k.value[:,:,0]])
        places.append(places[-1]+len(k.feature))
    match=tree.predict(x)
    forest=[v.tolist() for v in nodes]
    for i in range(len(x)):
        np.testing.assert_allclose(match[i],memory.predict(forest,x[i]),atol=2.e-12,rtol=0.)
    return dict(nodes=np.concatenate(nodes),places=places,observations=len(x),
         importance=tree.feature_importances_,version=sklearn.__version__)


def fit():
    if FIT.exists():
        raise FileExistsError(FIT)
    t=process_time()
    files=material()
    w,_=train.load(files)
    out=study(w)
    with FIT.open("xb") as f:
        np.savez_compressed(f,**out,cpu=process_time()-t,pins=json.dumps(delivery.pins(files)))
    print(out["observations"],len(out["nodes"]),process_time()-t,out["importance"],flush=True)


def load(files):
    files.update(material()|{FIT})
    with np.load(FIT,allow_pickle=False) as a:
        d=json.loads(str(a["pins"]))
        assert d==delivery.pins(map(Path,d))
        files.update(map(Path,d))
        nodes=a["nodes"]
        b=a["places"]
        assert nodes.shape==(b[-1],4+OPTIONS) and len(b)==65
        return [nodes[i:j].tolist() for i,j in zip(b,b[1:])],float(a["cpu"])


if __name__=="__main__":
    fit()
