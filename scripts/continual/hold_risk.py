"""CL848. Learn a conditional distribution of next native measured increments."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from scipy.spatial.distance import cdist
from . import native_residual_priors as native, desk_play_fit as real

ROOT=Path('artifacts/cl848_hold_risk')
DESK=Path('artifacts/cl834_crossed_desk')
PRIOR=np.array([.2,.6,.2])
SOURCES=('table','desk','r7')


def onehot(velocity):
    index=(velocity>=.25).astype(int)-(velocity<=-.25).astype(int)+1
    return np.eye(3)[index]


def examples(motion):
    x=motion.design
    return x[:,:,[0,1,2,5,6,7]],onehot(motion.response+x[:,:,6])


def desk(u,q):
    # At selection i only the earlier readings plus the new reference are known.
    du=u-native.previous(u)
    return examples(native.signals(du[:-1],np.diff(q,axis=0),(native.previous(u)-q)[:-1],8.))


def combine(records):
    return tuple(np.concatenate(parts) for parts in zip(*records,strict=True))


def evidence(query,bank,mask=None):
    # Retrieve observations twice under symmetric coordinate conventions.
    # Each direction carries one half of the observation weight.
    x,y=bank
    target=query.reshape(-1,6)
    points=x.reshape(-1,6)
    labels=y.reshape(-1,3)
    counts=np.zeros((len(target),3))
    for sign in (1,-1):
        for start in range(0,len(target),64):
            sl=slice(start,start+64)
            w=cdist(target[sl]*sign,points,metric='sqeuclidean')
            np.exp(-2.*w,out=w)
            if mask is not None:
                w*=mask[sl]
            counts[sl]+=.5*(w@labels[:,::sign])
    return counts.reshape(query.shape[:2]+(3,))


def probabilities(x,sources,activation):
    """All three measurements for time i arrive together after its prediction."""
    q,y=x
    time=np.repeat(np.arange(len(q)),3)
    visit=np.repeat(activation,3)
    earlier=time[:,None]>time[None,:]
    past=evidence(q,x,earlier)
    restart=evidence(q,x,earlier&(visit[:,None]==visit[None,:]))
    def mean(v):
        a=v+PRIOR
        return a/a.sum(axis=-1,keepdims=True)
    pred=dict(cold=mean(past),reset=mean(restart),quiet=onehot(np.zeros_like(q[:,:,0])),
              velocity=onehot(q[:,:,4]))
    for name,bank in sources.items():
        source=evidence(q,bank)
        source*=np.minimum(1.,4./np.maximum(source.sum(axis=-1,keepdims=True),1.e-12))
        pred[name]=mean(source+past)
        pred[name+'_frozen']=mean(source)
        pred[name+'_broken']=mean(source[:,:,::-1]+past)
    return pred


def data():
    tapes,digest=real.read()
    hashes={real.base.PUBLIC:digest}
    def load(path):
        data=path.read_bytes()
        hashes[str(path)]=sha256(data).hexdigest()
        return json.loads(gzip.decompress(data))
    table=load(native.stream.DONOR)['games']
    releases=[r for g in range(6) for r in load(DESK/f'part-{g}.json.gz')
              if r['role']=='body' and r['level'] is not None]
    assert len(releases)==18 and len(table)==24 and len(tapes)==18
    def sim(r):
        readings=r['prefix']['prep']+r['trace']
        return desk(*(real.base.counts(np.array([t[k][1:4] for t in readings])) for k in ('issued','measured')))
    sources=dict(table=combine([examples(native.game(g)) for g in table]),
                 desk=combine([sim(r) for r in releases]),r7=combine([desk(r.u,r.q) for r in tapes[:10]]))
    return sources,tapes[10:],hashes


def statistics(tapes,sources):
    records=[desk(t.u,t.q) for t in tapes]
    q,y=combine(records)
    ids=np.concatenate([np.full(len(t.q)-1,t.index) for t in tapes])
    pred=probabilities((q,y),sources,ids)
    loss={k:np.square(p-y).sum(axis=-1) for k,p in pred.items()}
    binary={k:np.square(p[:,:,1]-y[:,:,1]) for k,p in pred.items()}
    def summary(mask):
        if not np.any(mask):
            return None
        return dict(n=int(mask.sum()),moving=int((y[:,:,1][mask]==0).sum()),
                    brier={k:float(v[mask].mean()) for k,v in loss.items()},
                    binary={k:float(v[mask].mean()) for k,v in binary.items()},
                    wrong_quiet={k:int(((p[:,:,1][mask]>=.9)&(y[:,:,1][mask]==0)).sum()) for k,p in pred.items()})
    velocity=onehot(q[:,:,4])
    reversed_move=(velocity[:,:,0]*y[:,:,2]+velocity[:,:,2]*y[:,:,0])>0
    held=np.concatenate([np.r_[False,~np.any(np.diff(t.u[:-1],axis=0),axis=1)] for t in tapes])
    index=np.concatenate([np.arange(len(t.u)-1) for t in tapes])
    last=np.concatenate([np.full(len(t.u)-1,t.last) for t in tapes])
    def tile(v):
        return np.broadcast_to(v[:,None],q.shape[:2])
    masks=dict(held=tile(held),changed=tile(~held),early=tile(index<5),final=tile(index>=last),
               material=y[:,:,1]==0,reversal=reversed_move,all=tile(index>=0))
    scores={k:summary(mask) for k,mask in masks.items()}
    groups={t.index:{k:summary(mask&tile(ids==t.index)) for k,mask in masks.items()} for t in tapes}
    reversals=[dict(activation=int(ids[i]),interval=int(index[i]),axis=real.base.AXES[j],held=bool(held[i]),
                    sign=int(y[i,j,2]-y[i,j,0]),correct={k:float(p[i,j]@y[i,j]) for k,p in pred.items()})
               for i,j in zip(*np.nonzero(reversed_move),strict=True)]
    return dict(scores=scores,groups=groups,reversals=reversals)


def evaluate(sources,tapes):
    main=statistics(tapes,sources)
    # Remove 56 from the actual history, including future updates.
    other=statistics([t for t in tapes if t.index!=56],sources)
    def held(d):
        rows=[v['held']['brier'] for v in d['groups'].values()]
        return {k:np.array([r[k] for r in rows]) for k in rows[0]}
    h,restricted=held(main),held(other)
    tests={}
    for k in SOURCES:
        d=h['cold']-h[k]
        tests[k]={c:bool(h[k].mean()<=.9*h[c].mean()) for c in
                  ('cold',k+'_frozen',k+'_broken','quiet','velocity')}
        tests[k].update(trim=bool(d.sum()>d.max()),without56=bool(restricted[k].mean()<restricted['cold'].mean()))
        for event in ('material','reversal'):
            e=main['scores'][event]['brier']
            tests[k][event]=e[k]<=e['cold']
    average=lambda v:{k:float(x.mean()) for k,x in v.items()}
    return dict(main=main,without56=other,held_macro=average(h),held_macro_without56=average(restricted),
                tests=tests,passed={k:all(v.values()) for k,v in tests.items()})


if __name__=='__main__':
    start=process_time()
    sources,tapes,hashes=data()
    result=dict(evaluate(sources,tapes),hashes=hashes,intervals={k:len(x) for k,(x,y) in sources.items()})
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['held_macro'],result['tests'],'CPU',process_time()-start)
