"""Fast pitch practice. The hold grade only exists in the simulator."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import soft_stop131 as motor, power_practice130_train as previous
from . import pitch_share127_factors as slope
from .power_practice130 import rig,bank,base,delivery,STEPS,HIGH,MIDDLE,replace
from .power_practice130_train import fast

ROOT=Path("artifacts/cl2131_soft_stop")
PLAN=ROOT/"PROTOCOL.md"
HEAD=Path(motor.__file__).with_suffix(".hpp")
CHECK=ROOT/"checks.json"
W=48+motor.N
OUT=24
PROFILES={"high":HIGH,"middle":MIDDLE}
SEED=2131100
PILOT=128
EPOCHS=560


def parameters(files):
    files.update({Path(__file__),Path(motor.__file__),Path(slope.__file__),HEAD,PLAN})
    return np.r_[previous.load(files)[0],np.zeros(motor.N)]


def body(profile):
    text=fast.body(profile)
    changes=[
      ("namespace lab96 {",HEAD.read_text()+"\nnamespace lab96 {"),
      ("Drive brain{};","Drive brain{}; smooth131::Cost cost{};"),
      ("practice(rig,base,w+k*width",f"practice(rig,base,w+k*{W}"),
      ("out+dest*outputs",f"out+dest*{OUT}"),
      ("u=brain.issue(prior,change,eye.h,eye.v,eye.x,eye.dx,fresh,ref,rate,q,dq);","""
            T before=brain.shift;
            T request=brain.issue(prior,change,eye.h,eye.v,eye.x,eye.dx,fresh,ref,rate,q,dq);
            u=smooth131::evaluate(w+48,request,rate,ref,q,dq,j/30.-eye.stamp);
            for(int k=0;k<3;k++)if(u[k]!=request[k]){
                brain.shift[k]=before[k]; brain.slide[k]=0.;
            }
            cost.last_step=std::max({std::abs(u[0]),std::abs(u[1]),std::abs(u[2])});"""),
      ("if(eye.expired && end==steps)end=j;","""
        if(eye.expired && end==steps)end=j;
        auto held=[&](){
            Rig87 world=state;
            double readings[22*26];
            world.court.observe(readings);
            cost.lo=cost.hi=cost.z=cost.start_z=readings[8];
            T last{};
            for(int k=0;k<3;k++)last[k]=readings[k+2];
            for(int m=0;m<15;m++){
                world.court.step(ref.data(),readings,true,world.motor,false);
                cost.held(readings,last);
                for(int k=0;k<3;k++)last[k]=readings[21*26+k+2];
            }
        };
        if(j==end)held();"""),
      ("int index=j*20;","if(j==steps-1 && end==steps)held();\n        int index=j*20;"),
      ("effort+=speed*speed;","""effort+=speed*speed;
                if(dq[k]*speed<0.){
                    cost.turns++;
                    if(std::min(std::abs(dq[k]),std::abs(speed))>=2.)cost.harsh++;
                }
"""),
      ("if(mode!=1 && mode!=2)saved=learn;","""
    if(cost.steps!=15)throw std::logic_error("bad hold");
    double overshoot=std::max(cost.hi-std::max(cost.z,cost.start_z),std::min(cost.start_z,cost.z)-cost.lo);
    double extra[]={rough,effort,cost.turns,cost.harsh,cost.last_step,1000.*cost.travel,
                  cost.distance,1000.*overshoot,score.energy};
    std::copy(extra,extra+9,out+15);
    if(mode!=1 && mode!=2)saved=learn;""")]
    for a,b in changes:
        text=replace(text,a,b)
    return text


@lru_cache(maxsize=2)
def native(profile):
    fn=rig.blade.compile_source(body(profile)).face96_trials
    v=rig.blade.ARRAY
    fn.argtypes=[v,v,ct.c_int,v,v,v,v,ct.c_int,ct.c_int,ct.c_int,v,ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def run(d,w,profile,mode="carry",trace=False):
    w=np.atleast_2d(w)
    g,f=d.p.shape[:2]
    args=[np.require(v,dtype=float,requirements="AC") for v in (w,d.p,d.k,d.config,d.lens)]
    if (not g or not f or not len(w) or w.shape!=(len(w),W) or d.p.shape!=(g,f,192)
        or d.k.shape!=(g,3,3,11) or d.config.shape!=(g,30) or d.lens.shape!=(g,f,STEPS,7)
        or not all(np.isfinite(v).all() for v in args) or np.any(d.lens[...,0]<0.)
        or np.any(d.lens[...,0]>60.) or profile not in PROFILES.values()
        or np.any((d.lens[...,0]>0)&(d.lens[...,1]+.00481>np.arange(STEPS)/30.))):
        raise ValueError("invalid practice")
    shape=(len(w),g,f)
    out=np.empty((*shape,OUT))
    tape=np.empty((*shape,STEPS,26)) if trace else None
    mem=np.empty((*shape,10)) if trace else None
    if native(profile)(base.prior(),args[0],len(w),*args[1:],g,f,fast.MODES.index(mode),out,
                 tape.ctypes.data if trace else None,mem.ctypes.data if trace else None):
        raise ValueError("outside motion or tool model")
    if not np.isfinite(out).all():
        raise ArithmeticError("invalid movement")
    return (out,tape,mem) if trace else out


def draw(seed,n=8,offers=4,test=False):
    d=fast.draw(seed,n,offers,test)
    rng=np.random.default_rng([seed,131])
    tilt=rng.uniform(-4.5 if test else -4.,8. if test else 7.,(n,1))
    d.p[:]=slope.slope(d.p,np.deg2rad(tilt))
    # Keep general arm practice and emphasize the coupled actuator families.
    for i,config in enumerate(d.config):
        if config[0]==0 and i%4!=0 and rng.random()<.74:
            index=41+int(rng.integers(5))+(5 if test else 0)
            config[0]=1.
            config[1]=rng.uniform(.007,.020 if test else .014)
            config[3:]=base.acquisition.rig.body._law(base.acquisition.ARMS[f"omit_{index}"])
    return d


def hold_check(d,w,profile):
    legacy=fast.run(d,w[:48],"carry",True,profile)
    s,u,m=run(d,w,profile,"carry",True)
    for x,y in zip((s[...,:15],u,m),legacy,strict=True):
        np.testing.assert_array_equal(x,y)


def benefit(x):
    run=x[...,1]
    lifts=(x[...,4]+.22*x[...,2]+.5*x[...,3]+
           1.55*(run>=1)+2.5*(run>=2)+4.*(run>=3)+1.8*np.maximum(0.,run-3.))
    losses=((run==0)&(run[-1]>0))*3.2+((run<3)&(run[-1]>=3))*3.0
    smooth=x[...,15]/(100.+x[...,16])
    residual=.021*x[...,20]+.005*x[...,21]+.021*x[...,22]+.024*x[...,19]
    return (lifts-losses-.48*smooth-.000026*x[...,15]-.047*x[...,18]-.08*x[...,5]
                -residual).mean(axis=(1,2))


def summary(r):
    good=r[r[...,13]<STEPS]
    nums=[int(np.sum(r[...,1]>=k)) for k in (1,2,3,4,8)]
    return dict(count=nums,active=len(good),total=int(r[...,1].sum()),
        travel=np.percentile(good[:,20],[50,90,100]).tolist(),mean=float(good[:,20].mean()),
        motion=good[:,15:].mean(axis=0).tolist())


def choose(x):
    a,b=map(summary,x)
    passed=(a["count"][2]>=.75*b["count"][2] and
                (a["travel"][0]<=b["travel"][0]*2./3. or a["mean"]<=b["mean"]*2./3.))
    return dict(new=a,old=b,passed=passed)


def fit(name):
    profile=PROFILES[name]
    files=set()
    t=process_time()
    original=parameters(files)
    facts=json.loads(CHECK.read_bytes())
    assert facts["pins"]==delivery.pins(files|{Path(facts["check"])})
    files.update({Path(facts["check"]),CHECK})
    es=bank.es.Population(np.zeros(motor.N),np.random.default_rng([SEED,profile[0]]),.70,18)
    def proposals(batch):
        return np.column_stack((np.tile(original[:48],(len(batch),1)),batch))
    history=[]
    for i in range(EPOCHS):
        d=draw(SEED+i)
        w=proposals(np.vstack([es.proposals(),es.mean,np.zeros(motor.N)]))
        y=run(d,w,profile)
        price=benefit(y)
        es.update(price[:-2])
        history.append([price[-2],price[-1],price[:-2].max(),es.scale,
                    *(float(r[...,20].mean()) for r in y[-2:]),
                    *(float(np.sum(r[...,1]>=k)) for k in (1,2,3,4) for r in y[-2:])])
        if (i+1)%32==0:
            print(name,i+1,np.round(np.mean(history[-32:],0),3),round(process_time()-t,2),flush=True)
        if i+1==PILOT:
            candidate=proposals([es.mean,np.zeros(motor.N)])
            x=np.concatenate([run(draw(SEED+600+j,16,6,True),candidate,profile)
                            for j in range(12)],axis=1)
            decision=choose(x)
            print("pilot",decision,flush=True)
            if not decision["passed"]:
                break
    with (ROOT/f"{name}.npz").open("xb") as f:
        np.savez_compressed(f,original=original,w=np.r_[original[:48],es.mean],
           history=history,decision=json.dumps(decision),pilot=x,pins=json.dumps(delivery.pins(files)),
           cpu=process_time()-t)


if __name__=="__main__":
    for key in sys.argv[1:]:
        fit(key)
