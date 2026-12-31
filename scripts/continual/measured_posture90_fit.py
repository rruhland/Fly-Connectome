"""Learn both the effect of achieved posture and its desirability."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import measured_posture90_bank as bank, measured_posture90 as reader
from .measured_posture90_bank import delivery,ROOT,COUNT,POSITIONS

OUT=ROOT/"fit.json"
PLAN=ROOT/"TRANSFER.md"


def examples(files):
    pins=delivery.pins(bank.sources())
    data=[]
    cost=0.
    for i in range(COUNT):
        path=ROOT/f"practice-{i}.json.gz"
        d=delivery.read(path)
        assert d["pins"]==pins and d["i"]==i
        files.add(path)
        data.append(d["groups"])
        cost+=d["cpu"]
    return data,cost


def coefficients(a):
    z=a-np.nanmean(a,axis=(1,2),keepdims=True)
    z=z[np.isfinite(z[...,0])]
    slopes={}
    for k,cols in (("measured",[0,5,6,7]),("requested",[0,8,9,10])):
        b,err,_,_=np.linalg.lstsq(z[:,cols],z[:,1],rcond=None)
        slopes[k]=dict(b=b.tolist(),rmse=float(np.sqrt(err.item()/len(z))))
    supported=a[np.isfinite(a[...,0])]
    mis=supported[:,8:]-supported[:,5:8]
    errors=np.stack([((mis*x).sum(axis=0)/np.maximum(1,x.sum(axis=0))) for x in
                      (supported[:,8:]<=-2,supported[:,8:]>=2)])
    return slopes,errors.tolist(),len(z)


def fit(data):
    def pack(key,fill=None):
        return np.array([[[r[key] if r[key] is not None else fill for r in g] for g in room]
                             for room in data])
    a=pack("evidence",[np.nan]*11)
    slopes,errors,n=coefficients(a)
    z=pack("score")
    r=(z+.45*(z>=2)+.45*(z>=3)+.4*(z>0)+.25*(pack("encounters")>=3)
         -.1*pack("measured")[...,2]/450.-.06*pack("coast")/10.)
    utility=r.mean(axis=2)
    w=np.exp((utility-utility.max(axis=1,keepdims=True))/.22)
    w/=w.sum(axis=1,keepdims=True)
    pos=np.nan_to_num(np.nanmean(a[...,5:8],axis=2))
    target=(pos*w[...,None]).sum(axis=1)
    model=dict(response=slopes["measured"]["b"],readout=np.zeros((3,3)).tolist(),shortfall=errors)
    x=[]
    y=[]
    for i,room in enumerate(a):
        for pose,rows in zip(POSITIONS,room,strict=True):
            memory=reader.Memory(model)
            for e in rows[:-1]:
                if memory.receive(e,pose,practice=True):
                    x.append(memory.state())
                    y.append(target[i])
    x,y=map(np.asarray,(x,y))
    model.update(readout=np.linalg.solve(x.T@x+np.diag([0.,30.,125.]),x.T@y).T.tolist(),
                 goals=target.tolist(),utility=utility.tolist(),slopes=slopes,n=n,teaching=len(x),
                 counts=[(z>=k).sum(axis=(0,2)).tolist() for k in (1,2,3)])
    return model


def run():
    t=process_time()
    files={Path(__file__),Path(reader.__file__),PLAN}|bank.sources()
    data,cost=examples(files)
    d=fit(data)
    d.update(cpu=process_time()-t,acquire=cost,pins=delivery.pins(files))
    print({k:d[k] for k in ("readout","response","shortfall","slopes","n","teaching","counts","cpu","acquire")})
    with OUT.open("x") as f:
        json.dump(d,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
