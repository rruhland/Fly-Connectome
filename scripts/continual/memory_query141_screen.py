"""A counterfactual simulator table is used only by the offline scorer.

All motions start at rest. Within each attempt each feedback function responds
to its own observations. Past public entries always come from selected paths.
"""
from pathlib import Path
import json
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import memory_query141_train as train
from .memory_query141_train import source,study,delivery,PROFILES,motor,ROOT

ROLES=(*motor.ROLES,"wrong","flight_changed","body_changed","later_rise")
NAMES=ROLES+tuple(f"fixed{k}" for k in range(motor.OPTIONS))
SEED=2141400
BATCH=24


def review(d,w,profile):
    x,tape,memory=source.run(d,w,profile,True)
    np.testing.assert_array_equal(x,source.run(d,w,profile))
    assert not memory.any()
    summaries=[]
    for i,room in enumerate(tape[0]):
        summaries.append([])
        for j,rows in enumerate(room):
            first=train.cue(rows)
            entries=[]
            for k in range(len(w)):
                other=tape[k,i,j]
                assert first==train.cue(other)
                entries.append(train.observe(other,k,first))
            summaries[-1].append((first,entries))
    # The controller never sees these trajectories or any of their grades.
    return x,summaries,tape


def query(role,ours,peer):
    if role=="wrong":
        return peer
    if role not in ("flight_changed","body_changed"):
        return ours
    a=ours.entries[::-1]
    b=peer.entries[::-1]
    mixed=motor.Memory()
    left,right=motor.CUE+motor.FLIGHT,motor.WIDTH-motor.OPTIONS
    def alter(u,v):
        if role=="flight_changed":
            return v[:left]+u[left:]
        return u[:left]+v[left:right]+u[right:]
    mixed.entries=[alter(u,b[k]) if k<len(b) else u for k,u in enumerate(a)][::-1]
    return mixed


def disclosure(offer,role,own,peer,models):
    """The only arguments supplied to the selection algorithm."""
    if offer is None:
        return 0
    return query(role,own,peer).choose(offer,models)


def choose(models,cues,roles=ROLES):
    n=len(cues)
    length=len(cues[0])
    assert all(len(v)==length for v in cues)
    out=np.zeros((len(roles),n,length),np.int8)
    original=motor.forest
    votes={}
    def cached(trees,x):
        if x not in votes:
            votes[x]=original(trees,x)
        return votes[x]
    with patch.object(motor,"forest",cached):
        for a,role in enumerate(roles):
            stores=[motor.Memory(role if role in motor.ROLES else "carry") for _ in cues]
            for j in range(length):
                pending=[]
                for i,room in enumerate(cues):
                    start,entries=room[j]
                    k=disclosure(start,role,stores[i],stores[(i+1)%n],models)
                    out[a,i,j]=k
                    item=entries[k]
                    # The comparison omits lessons with no *visible* later
                    # rise of at least 45 mm relative to the original surface.
                    # There is no use of actual contact, grade or simulator data.
                    if role=="later_rise" and item is not None and item[motor.CUE+3]<.066:
                        item=None
                    pending.append(item)
                for store,z in zip(stores,pending,strict=True):
                    store.add(z)
    assert np.all(out[:,:,0]==out[0:1,:,0])
    return out


def decisions(data,choices):
    n,m=data.shape[1:3]
    return data[choices,np.arange(n)[None,:,None],np.arange(m)[None,None,:]]


def test(d,w,models,profile):
    x,cues,tape=review(d,w,profile)
    choices=choose(models,cues)
    n,m=d.p.shape[:2]
    constants=np.broadcast_to(np.arange(len(w),dtype=np.int8)[:,None,None],(len(w),n,m))
    choices=np.concatenate([choices,constants])
    out=decisions(x,choices)
    q=decisions(tape[...,8:11],choices)
    u=decisions(tape[...,23:26],choices)
    v=decisions(tape[...,11:14],choices)
    rough=np.stack([np.sum(np.diff(v,2,axis=3)**2,axis=(3,4)),np.sum(v**2,axis=(3,4)),
                np.sum(np.abs(v),axis=(3,4))],axis=-1)
    changed=np.stack([(v!=v[:1]).any(axis=(3,4)) for v in (u,q)],axis=-1)
    np.testing.assert_array_equal(out[0,:,0],out[ROLES.index("reset"),:,0])
    return out,choices,rough,changed


def compare(x,y):
    diff=x[...,1]-y[...,1]
    totals=diff.sum(axis=1)
    return dict(gained=int((diff>0).sum()),lost=int((diff<0).sum()),more=int(diff.sum()),
           omit=int(totals.sum()-totals.max()),levels={k:dict(gain=int(((x[...,1]>=k)&(y[...,1]<k)).sum()),
                      lost=int(((x[...,1]<k)&(y[...,1]>=k)).sum())) for k in (1,2,3,4,8)})


def report(x,k,rough,changed):
    rows={}
    for i,key in enumerate(NAMES):
        s=x[i]
        a=study.summary(s)
        a["lower"]=[int(np.sum(s[...,2]>=t)) for t in (1,2,3,4,8)]
        a["higher"]=[int(np.sum(s[...,3]>=t)) for t in (1,2,3,4,8)]
        a["profile"]=np.bincount(k[i].reshape(-1),minlength=motor.OPTIONS).tolist()
        a["time"]=[study.summary(r[:,None])["count"] for r in s.transpose(1,0,2)]
        a["command"],a["body"]=changed[i].sum(axis=(0,1)).tolist()
        a["selection"]=int(np.sum(k[i]!=k[0]))
        jerk,speed,path=rough[i].sum(axis=(0,1))
        a["jerk_s2"]=float(900*np.sqrt(jerk/speed))
        a["path"]=float(path/np.prod(s.shape[:2]))
        rows[key]=a
    a,b=rows["carry"],rows["reset"]
    proceed=sum(a["count"][1:3])>=1.05*sum(b["count"][1:3]) and a["total"]>b["total"] and (
             a["count"][0]>=.98*b["count"][0])
    return dict(rows=rows,proceed=proceed,
           changes={key:compare(x[0],x[i]) for i,key in enumerate(NAMES) if i})


def make(name):
    t=process_time()
    files={Path(__file__)}
    w,models,cpu,counts=train.load(name,files)
    series=[]
    for i in range(BATCH):
        series.append(test(study.draw(SEED+i,16,6,True),w,models,PROFILES[name]))
        if (i+1)%6==0:
            print(name,i+1,round(process_time()-t,2),flush=True)
    data=[np.concatenate(xs,axis=1) for xs in zip(*series,strict=True)]
    stats=report(*data)
    for k,v in stats["rows"].items():
        print(name,k,v["count"],v["total"],round(v["jerk_s2"],1),flush=True)
    print(name,stats["proceed"],flush=True)
    path=ROOT/f"screen-{name}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,data=data[0],motion=data[2],choices=data[1],changed=data[3])
    with (ROOT/f"screen-{name}.json").open("x") as f:
        json.dump(dict(**stats,cpu=cpu+process_time()-t,training=counts,
                 pins=delivery.pins(files|{path})),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    for key in sys.argv[1:]:
        make(key)
