"""Mechanism test in simulation. Future-seeing search. Never a movement policy."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import grip_cycle115 as lab
from .grip_cycle115 import c,delivery,play,rig,source,HORIZON,blade,panel

ROOT=Path("artifacts/cl2128_velocity_room")
PLAN=ROOT/"PROTOCOL.md"
MODES=((8,4),(8,8),(12,6),(16,8))
HEIGHTS=(0,160)
OUT=ROOT/"tapes.npz"


def code():
    body=lab.CPP.read_text()
    changes=(
     ("struct State {","thread_local double cap=8.,accel=4.;\nstruct State {"),
     ("8.,d,std::floor((d+4)*.5)","cap,d,std::floor((d+accel)*.5)"),
     ("rate[i]-4.","rate[i]-accel"),("rate[i]+4.","rate[i]+accel"),
     ("aim[i]=a*amplitude[i]+mean[i]+draw()*wide;",
      "aim[i]=(a*amplitude[i]+mean[i]+draw()*wide)*(cap/8.);"),
     ("int solve115(const void* initial,","int solve128(double rate,double delta,const void* initial,"),
     ("Result r=probe(","cap=rate; accel=delta; Result r=probe("))
    for key,value in changes:
        assert body.count(key)==1
        body=body.replace(key,value)
    return rig.source()+"\n"+body


@lru_cache(maxsize=1)
def teacher():
    lib=blade.compile_source(code())
    fn=lib.solve128
    fn.argtypes=[ct.c_double,ct.c_double,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_double,
                 blade.ARRAY,blade.ARRAY]
    fn.restype=ct.c_int
    return fn


def check(u,start,rate,delta):
    if (rate,delta) not in MODES or u.shape!=(HORIZON,5) or not np.isfinite(u).all():
        raise ValueError("invalid projected motion")
    if (u[:start].any() or u[:,[0,4]].any() or abs(u).max()>34 or
        not np.array_equal(u,np.rint(u)) or np.any(np.diff(u[-2:],axis=0)) or
        abs(np.diff(u,axis=0)).max()>rate or abs(np.diff(u,n=2,axis=0)).max()>delta):
        raise ValueError("invalid simulated rate")
    return u


def find(p,k,model,row,rate,delta):
    s=row["start"]
    u=np.zeros((HORIZON,5))
    if not row["active"]:
        return u,0
    if (rate,delta) not in MODES or not 1<=s<=30:
        raise ValueError("not a registered case")
    seed=2128000+8*row["i"]+row["j"]
    teacher_input=np.ascontiguousarray(np.array(row["command"],float)[:,1:4])
    w=lab.arena(p,k,model,"desk_pitch")
    w.advance(u[None,:s],dense=True)
    out=np.zeros((HORIZON,3))
    found=teacher()(rate,delta,w.mem.ctypes.data,s,seed,16,24,9.6,teacher_input,out)
    if found<0:
        raise ValueError((found,seed,s))
    u[:,1:4]=out
    return check(u,s,rate,delta),found


def archive(h):
    return panel.ROOT/f"height-{h}.json.gz"


def get(h,files):
    path=archive(h)
    data=delivery.read(path)
    assert data["pins"]==delivery.pins(map(Path,data["pins"]))
    files.update({path,*map(Path,data["pins"])})
    rows=data["groups"]["carry"]
    assert [(r["i"],r["j"]) for r in rows]==[(i,j) for i in range(8) for j in range(8)]
    return rows


def run():
    t=process_time()
    files={Path(__file__),PLAN,lab.CPP,Path(lab.__file__),lab.PLAN,Path(panel.__file__),
          Path(source.__file__),*rig.sources()}
    actions=np.zeros((len(HEIGHTS),len(MODES),64,HORIZON,5),np.int16)
    claim=np.zeros(actions.shape[:3],np.int16)
    for a,h in enumerate(HEIGHTS):
        rows=get(h,files)
        for i in range(8):
            p,k,_,model=source.source(i,h)
            for j,point in enumerate(p):
                b=i*8+j
                row=rows[b]
                for m,opt in enumerate(MODES):
                    u,y=find(point,k,model,row,*opt)
                    actions[a,m,b]=u
                    x=lab.run(point,k,model,"desk_pitch",u)
                    assert lab.powers(x)[0]>=y
                    claim[a,m,b]=y
            print(h,i,[(claim[a]>=v).sum(axis=1).tolist() for v in (1,2,3,4,8)],
                      round(process_time()-t,2),flush=True)
    with OUT.open("xb") as f:
        np.savez_compressed(f,u=actions,y=claim,pins=json.dumps(delivery.pins(files)),
                          cpu=process_time()-t)


if __name__=="__main__":
    run()
