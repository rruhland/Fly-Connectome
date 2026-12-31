"""Offline practice of an acquired response to memories of early movement."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import numpy as np

from . import drift_read136 as motor, keep_motion135 as prior
from .keep_motion135 import replace,study,PROFILE,bank,fast,delivery,STEPS

ROOT=Path("artifacts/cl2136_drift_read")
PLAN=ROOT/"PROTOCOL.md"
FIT=ROOT/"fit.npz"
SEED=2136100
PILOT=144
FINAL=480
W=120


def first(files):
    files.update({Path(__file__),Path(motor.__file__),PLAN})
    return np.r_[prior.load(files)[0][0],np.zeros(48)]


def code():
    text=replace(study.body(PROFILE),"Drive brain{};","Drive brain{}; int arrived=-1;")
    text=replace(text,"T before=brain.shift;","""if(fresh)arrived=j;
            if(arrived<0)throw std::logic_error("unknown exposure");
            T before=brain.shift;""")
    text=replace(text,"q,dq,j/30.-eye.stamp);","q,dq,(j-arrived)/30.);")
    changes=(
      ("struct Lesson {","struct Lesson { double flow=0.; int episodes=0;"),
      ("Drive brain{};","""Drive brain{};
    double origin=-1.,horizontal=0.;
    int views=0;
    const double context=std::clamp(saved.flow/.17,-1.5,1.5);
    double weights[48];
    for(int n=0;n<48;n++)weights[n]=w[n]+context*w[72+n];"""),
      ("change=brain.delta(w,learn", """if(fresh){
                if(origin<0.)origin=eye.stamp;
                else if(eye.stamp-origin<=.135){
                    horizontal+=std::clamp(eye.dx,-.5,.5);
                    views++;
                }
            }
            change=brain.delta(weights,learn"""),
      ("if(mode!=1 && mode!=2)saved=learn;", """
    if(mode!=1 && mode!=2)saved=learn;
    if(views>=2){
        ++saved.episodes;
        saved.flow+=(horizontal/views-saved.flow)/std::min(3,saved.episodes);
    }"""),
      ("w+k*72","w+k*120"))
    for left,right in changes:
        text=replace(text,left,right)
    return text


@lru_cache(maxsize=1)
def native():
    fn=study.rig.blade.compile_source(code()).face96_trials
    template=prior.native()
    fn.argtypes=template.argtypes
    fn.restype=template.restype
    return fn


def run(d,w,trace=False,face="carry"):
    if face not in ("carry","reset","frozen"):
        raise ValueError("wrong mode")
    fn=native()
    with patch.multiple(study,native=lambda _:fn,W=W):
        return study.run(d,w,PROFILE,face,trace)


def draw(seed,n=8,f=4,test=False,blind=False):
    return prior.sample(seed,n,f,test,blind)


def objective(x):
    a=x[...,1:,1]
    old=a[-1]
    v=x[...,1:,:]
    gain=.70*v[...,4]+.18*v[...,2]+.32*v[...,3]+2.*(a>=1)+2.7*(a>=2)+4.*(a>=3)
    gain+=1.9*np.maximum(0.,a-3.)
    lost=2.2*((old>=1)&(a<1))+.85*((old>=2)&(a<2))+.75*((old>=3)&(a<3))
    charge=.00003*v[...,15]+.024*v[...,18]+.005*v[...,20]+.012*v[...,22]
    return (gain-lost-charge).mean(axis=(1,2))


def compare(s):
    def quality(x):
        z=x[...,1]
        return [int((z>=k).sum()) for k in (1,2,3,4,8)]+[int(z.sum())]
    a,b,c=map(quality,s)
    return dict(carry=a,off=b,reverse=c,extend=(a[1]+a[2]>b[1]+b[2] and
                     a[2]>=b[2] and a[0]>=.95*b[0] and sum(a[1:3])>sum(c[1:3])))


def variants(w):
    x=np.stack([w]*3)
    x[1,72:]=0.
    x[2,72:]*=-1.
    return x


def fit():
    t=process_time()
    files=set()
    w=first(files)
    check=draw(SEED-1,8,2)
    for a,b in zip(run(check,w,True),prior.run(check,w[:72],trace=True),strict=True):
        np.testing.assert_array_equal(a,b)
    es=bank.es.Population(w[72:].copy(),np.random.default_rng(SEED-5),.46,20)
    history=[]
    for epoch in range(FINAL):
        d=draw(SEED+epoch)
        guesses=es.proposals()
        y=np.tile(w,(len(guesses)+2,1))
        y[:-2,72:]=guesses
        y[-2,72:]=es.mean
        result=run(d,y)
        assert np.all(result[:,:,0]==result[0:1,:,0])
        score=objective(result)
        es.update(score[:-2])
        history.append([score[-2],score[-1],score.max(),es.scale,
                 *(int((t[...,1]>=k).sum()) for k in (1,2,3,4) for t in result[-2:])])
        if (epoch+1)%48==0:
            print(epoch+1,np.round(np.mean(history[-48:],axis=0),2),round(process_time()-t,1),flush=True)
        if epoch+1==PILOT:
            candidate=np.r_[w[:72],es.mean]
            pilot=np.concatenate([run(draw(SEED+500+j,16,6,True),variants(candidate))
                         for j in range(16)],axis=1)
            decision=compare(pilot)
            print(decision,flush=True)
            if not decision["extend"]:
                break
    with FIT.open("xb") as f:
        np.savez_compressed(f,cpu=process_time()-t,w=np.r_[w[:72],es.mean],pilot=pilot,
                           history=history,pins=json.dumps(delivery.pins(files)))


def load(files):
    with np.load(FIT,allow_pickle=False) as f:
        pins=json.loads(str(f["pins"]))
        assert pins==delivery.pins(map(Path,pins))
        files.update({FIT,*map(Path,pins)})
        d=compare(f["pilot"])
        assert len(f["history"])==(FINAL if d["extend"] else PILOT)
        return f["w"],d,float(f["cpu"])


if __name__=="__main__":
    fit()
