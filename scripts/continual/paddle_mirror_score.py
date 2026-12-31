"""CL2014. Predict virtual contacts from previous real motions, with no motor access."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import paddle_mirror as mirror,field_drops as drops,body_mirror_score as study
from .paddle_mirror import court

ROOT=Path("artifacts/cl2014_paddle_mirror")
ARCHIVE=ROOT/"virtual.npz"
REPORT=ROOT/"summary.json"
STUDY=("zero","lag","roll_table_fixed","roll_table_carry","roll_cold_carry",
       "recur_table_carry","roll_table_split","roll_large_split","online_table_carry",
       "step_table_carry")
MEASURED=("encoders","plus_noise","shape","lead","lagged")


def conditions():
    rows=[]
    ids=[]
    for j,p in enumerate(drops.models()[0]):
        for e in (.54,.62,.74):
            start=court.config(p,law=(e,p[142],p[143]))
            for h in (.12,.17,.22,.27,.32):
                for sign in (0.,-1.,1.):
                    k=court.stationary(start,[sign*.027,sign*.008,h],
                                       (.046*sign,-.009*sign,-.03),(.0,sign*4.,sign))
                    rows.append(k)
                    ids.append([j,e,h,sign])
    return np.array(rows),np.array(ids)


def measurements(t,q,rng):
    from scipy.interpolate import PchipInterpolator
    x=mirror.resample(t,q)
    nominal=np.arange(1,len(x)+1)/30.
    def sample(tick):
        return np.column_stack([np.interp(tick,t,v) for v in q.T])
    # Do not extrapolate the last displacement or move the activation origin.
    y=q.copy()
    y[1:]+=rng.integers(-1,2,size=y[1:].shape)
    return dict(encoders=x,plus_noise=mirror.resample(t,y),
                shape=PchipInterpolator(t,q)(np.minimum(t[-1],nominal)),
                lead=sample(np.minimum(t[-1],nominal+.008)),
                lagged=sample(nominal-.008))


def trajectory(p,q):
    y=mirror.Replay(p).play(np.broadcast_to(q,(len(p),len(q),3)))
    np.testing.assert_allclose(y[:,:,-1,2:5],np.broadcast_to(q,(len(p),len(q),3)),
                               atol=2.e-12,rtol=0.)
    dense=y.reshape(len(p),-1,26)
    hits=dense[:,:,court.CLOSING]>0.
    first=np.argmax(hits,axis=1)
    ix=np.arange(len(first))
    z=dense[ix,first]
    end=z[:,court.FREE_Z]
    count=hits.sum(1)
    # Preserve the pre-separation height at the second hit.
    second=np.argmax(hits & (np.arange(hits.shape[1])>first[:,None]),axis=1)
    last=np.where(count>=2,second,hits.shape[1]-1)
    cap=np.minimum.accumulate(dense[:,:,court.LIVE],axis=1)
    good=(np.arange(hits.shape[1])>first[:,None])&(np.arange(hits.shape[1])<=last[:,None])
    good&=(cap>0)
    rise=np.maximum(0.,np.max(np.where(good,dense[:,:,court.FREE_Z],-1.),1)-z[:,court.BALL.stop-1])
    # Components for the evaluator, which never inform earlier predictions.
    data=np.column_stack((count,z[:,court.TIME],z[:,court.LIFT],z[:,court.VELOCITY.stop-1],
                          rise,z[:,court.RADIUS],z[:,court.BALL.stop-1]))
    data[count==0]=0.
    return data


def examples(tapes,runs):
    params,ids=conditions()
    out=[]
    rng=np.random.default_rng(201401)
    for i,(t,_,q,_) in enumerate(tapes):
        readings=measurements(t,q,rng)
        for name in STUDY:
            v=np.vstack([np.zeros(3),runs[name][i]])
            readings[name]=mirror.resample(t,v)
        labels=list(readings)
        out.append([trajectory(params,r) for r in readings.values()])
        print(41+i,len(t),sum(out[-1][0][:,0]>1),flush=True)
    return ids,labels,np.asarray(out)


def metrics(y,base):
    axes=(0,1)
    hit=y[:,:,0]>0
    landed=base[:,:,0]>0
    mask=hit&landed
    error=abs(y-base)
    assert np.max(abs(y[~hit]),initial=0.)==0.
    scores={"n":int(hit.size),"hits":int(hit.sum()),"matched":int(mask.sum()),
            "later":int((y[:,:,0]>=2).sum()),"later_reference":int((base[:,:,0]>=2).sum()),
            "second_wrong":int(((y[:,:,0]>=2)!=(base[:,:,0]>=2)).sum()),
            "wrong_count":int((y[:,:,0]!=base[:,:,0]).sum()),
            "direction_wrong":int(((y[:,:,2]>0)!=(base[:,:,2]>0))[mask].sum())}
    for j,label in enumerate(("count","time_ms","face_mm_s","outgoing_mm_s","rise_mm",
                              "radius_mm","height_mm")):
        e=error[:,:,j]*(1000 if j else 1.)
        valid=mask if j else np.ones_like(mask)
        scores[label]=dict(mean=float(e[valid].mean()),p95=float(np.percentile(e[valid],95)),
                    attempts=[float(a[b].mean()) if b.any() else None for a,b in zip(e,valid)])
    return scores


def score(ids,labels,data):
    names=(*MEASURED,*STUDY)
    if tuple(labels)!=names or data.shape!=(18,len(names),180,7) or not np.isfinite(data).all():
        raise ValueError("Invalid physical results")
    compare={}
    for ref in MEASURED:
        c={k:metrics(data[:,j],data[:,labels.index(ref)]) for j,k in enumerate(labels)}
        compare[ref]=c
    return compare


def main():
    start=process_time()
    history=json.loads(gzip.decompress(study.OUT.read_bytes()))
    parent=json.loads(study.REPORT.read_bytes())
    assert parent["pins"][str(study.OUT)]==sha256(study.OUT.read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/"PROTOCOL.md",Path(mirror.__file__),mirror.SOURCE,
           Path(court.__file__),court.CPP,court.CPP.with_name("fast_impact.cpp"),
           court.CPP.with_name("sliding_impact.inc"),Path(drops.__file__),drops.CURVES,drops.OLD,
           study.OUT,study.REPORT,Path(study.__file__),Path(study.source.__file__)]
    tapes=list(study.source.target())
    ids,labels,data=examples(tapes,history["runs"])
    summary=score(ids,labels,data)
    for k,v in summary["encoders"].items():
        print(k,v["matched"],v["second_wrong"],
              *[round(v[z]["mean"],3) for z in ("time_ms","face_mm_s","outgoing_mm_s","rise_mm")])
    with ARCHIVE.open("xb") as f:
        np.savez_compressed(f,config=ids,labels=labels,data=data)
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
          for p in (*paths,ARCHIVE)}
    source=study.desk.desk.SOURCE
    pins[source]=parent["pins"][source]
    with REPORT.open("x") as f:
        json.dump(dict(cpu=process_time()-start,pins=pins,scores=summary),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
