"""Repeat the fixed offline search, replacing the physical response only."""
import ctypes as ct
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import process_time
import numpy as np

from . import grip_cycle115 as lab, grip_cycle115_score as score
from .grip_cycle115 import rig,blade,c,delivery,ROOT,HORIZON

PLAN=ROOT/"RESPONSE.md"
OUT=ROOT/"response.json.gz"
SELECT="""
thread_local blade84::Spec mode115=blade84::desk_pitch;
extern "C" int change115(int f,int d,int s){
    using namespace blade84;
    mode115=desk_pitch;
    if(f)mode115.omega=strong.omega;
    if(d)mode115.decay=strong.decay;
    if(s)mode115.share=strong.share;
    return 0;
}
"""


@lru_cache(maxsize=2)
def library(search):
    once=rig.earlier.once
    source=once(rig.source(),"ordinal++; hit_time=now;",score.KICK+"ordinal++; hit_time=now;")
    source=once(source,'#include "joint_clock87.hpp"','#include "joint_clock87.hpp"\n'+SELECT)
    assert source.count("blade84::models[motor.kind]")==2
    source=source.replace("blade84::models[motor.kind]","mode115")
    if search:
        source+="\n"+lab.CPP.read_text()
    lib=blade.compile_source(source)
    lib.change115.argtypes=[ct.c_int]*3
    lib.step87.argtypes=rig.library().step87.argtypes
    if search:
        lib.solve115.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_double,
                               blade.ARRAY,blade.ARRAY]
    return lib


def start(x,k,model,choice,search=False):
    # All preparations at zero pitch and velocity. The alternative mode has
    # exactly zero response until the first impact.
    w=lab.arena(x,k,model,"desk_pitch")
    assert not np.any(w.pre[:, :, c.FLEX])
    w.lib=library(search)
    assert w.lib.change115(*choice)==0
    return w


def replay(x,k,model,choice,u):
    return start(x,k,model,choice).advance(u[None],dense=True)


def search(x,k,model,choice,r):
    s=r["start"]
    w=start(x,k,model,choice,True)
    original=np.ascontiguousarray(np.array(r['command'],float)[:,1:4])
    u=np.zeros((HORIZON,5))
    w.advance(u[None,:s],dense=True)
    out=np.zeros((HORIZON,3))
    found=w.lib.solve115(w.mem.ctypes.data,s,211500+8*r["i"]+r["j"],32,48,
                         8. if choice[0] else 9.6,original,out)
    if found<0:
        raise ValueError((found,s))
    u[:,1:4]=out
    lab.check(u,s)
    ext=np.vstack([u,np.repeat(u[-1:],15,axis=0)])
    d=replay(x,k,model,choice,ext)
    if choice in ((0,0,0),(1,1,1)):
        reference=score.evaluate(x,k,model,"strong" if choice[0] else "desk_pitch",ext,True)
        np.testing.assert_array_equal(reference,d)
    face=d.reshape(-1,26)
    hit=np.flatnonzero(face[:,c.CLOSING]>0)[0]
    reference=lab.run(x,k,model,"desk_pitch",u[:s])
    np.testing.assert_array_equal(face[:hit+1],reference.reshape(-1,26)[:hit+1])
    stop=int(np.flatnonzero(np.diff(u,axis=0).any(1)).max(initial=s-1)+2)
    stats=score.summarize(d,u,stop,r["end"])
    assert stats["all"][0]>=found
    delayed=dict(model,delay=model["delay"]+.005)
    lag=replay(x,k,delayed,choice,u)
    return dict(i=r["i"],j=r["j"],teacher=found,material=score.material(d),
                command=out.astype(int).tolist(),lag=lab.powers(lag),**stats)


def main():
    t=process_time()
    rows=lab.origins()
    files={PLAN,lab.HISTORY,lab.CPP,Path(__file__),Path(lab.__file__),Path(score.__file__),
           ROOT/"summary.json",*rig.sources()}
    data={}
    for choice in product((0,1),repeat=3):
        key="".join(map(str,choice))
        runs=[]
        for i in (0,4):
            p,k,_,model=lab.source.source(i,160)
            for j,x in enumerate(p):
                runs.append(search(x,k,model,choice,rows[8*i+j]))
        print(key,round(process_time()-t,3),[r["all"][0] for r in runs],flush=True)
        data[key]=runs
    delivery.store(OUT,dict(rows=data,cpu=process_time()-t,pins=delivery.pins(files)))


if __name__=="__main__":
    main()
