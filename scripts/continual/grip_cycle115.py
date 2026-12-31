"""Offline test of stored flex across true powered 3D rebounds. No player interface."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import reversal111_panel as panel
from . import joint_clock87 as rig
from .joint_clock87 import blade, c, play
from .reversal111_panel import delivery,source

ROOT = Path("artifacts/cl2115_grip_cycle")
PLAN = ROOT/"PROTOCOL.md"
HISTORY = panel.ROOT/"height-160.json.gz"
CPP = Path(__file__).with_suffix(".cpp")
TOOLS = {"rigid":9., "desk_pitch":9.6, "mild":10., "strong":8.}
HORIZON = 120


def code():
    return rig.source()+"\n"+CPP.read_text()


@lru_cache(maxsize=1)
def teacher():
    lib=blade.compile_source(code())
    fn=lib.solve115
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_double,
                 blade.ARRAY,blade.ARRAY]
    fn.restype=ct.c_int
    return fn


def origins():
    data=delivery.read(HISTORY)
    assert data['pins']==delivery.pins(map(Path,data['pins']))
    return data['groups']['carry']


def arena(p,k,model,tool):
    return rig.Court(p,k,np.zeros(3),**dict(model,tool=tool))


def search(p,k,model,tool,row,beam=24,width=32):
    seed=211500+8*row["i"]+row["j"]
    s=row['start']
    original=np.ascontiguousarray(np.array(row['command'],float)[:,1:4])
    u=np.zeros((HORIZON,5))
    w=arena(p,k,model,tool)
    w.advance(u[None,:s],dense=True)
    out=np.zeros((HORIZON,3))
    found=teacher()(w.mem.ctypes.data,s,seed,beam,width,TOOLS[tool],original,out)
    if found<0:
        raise ValueError((found,seed,tool,s))
    u[:,1:4]=out
    check(u,s)
    return u,found


def check(u,s):
    assert u.shape==(HORIZON,5) and not np.any(u[:s]) and not np.any(u[:,[0,4]])
    assert np.array_equal(u,np.rint(u)) and abs(u).max()<=34 and not np.any(np.diff(u[-2:],axis=0))
    assert abs(np.diff(u,axis=0)).max()<=8 and abs(np.diff(u,n=2,axis=0)).max()<=4


def run(p,k,model,tool,u):
    w=arena(p,k,model,tool)
    return w.advance(u[None],dense=True)


def powers(d):
    hits=c.contacts(d)
    heights=play.lift.common_heights(d,c)
    return [play.lift.streak(hits,heights,h) for h in (.045,.05)]


def demo(beam,width):
    from time import process_time
    t=process_time()
    rows=origins()
    for i in (0,4):
        p,k,_,model=source.source(i,160)
        r=rows[i*8]
        for tool in TOOLS:
            u,found=search(p[0],k,model,tool,r,beam,width)
            dense=run(p[0],k,model,tool,u)
            print(i,tool,found,powers(dense),round(process_time()-t,2),flush=True)
            print(' '.join('%d:%d/%d/%d'%(round(h[3]*30),h[0]*1000,min(v)*1000,h[2]*1000)
                 for h,v in zip(c.contacts(dense),play.lift.common_heights(dense,c))))
            assert powers(dense)[0]>=found


def screen(tool):
    from time import process_time
    start=process_time()
    rows=origins()
    results=[]
    files={PLAN,ROOT/"SCREEN.md",Path(__file__),CPP,HISTORY,*rig.sources()}
    for i in range(8):
        p,k,_,model=source.source(i,160)
        for j,x in enumerate(p):
            r=rows[8*i+j]
            assert (r["i"],r["j"],r["active"])==(i,j,True)
            u,n=search(x,k,model,tool,r,32,48)
            d=run(x,k,model,tool,u)
            grade=powers(d)
            assert grade[0]>=n
            results.append(dict(teacher=n,score=grade,command=u[:,1:4].astype(int).tolist()))
        print(tool,i,[a['score'][0] for a in results[-8:]],round(process_time()-start,3),flush=True)
    delivery.store(ROOT/(tool+".json.gz"),dict(rows=results,cpu=process_time()-start,pins=delivery.pins(files)))


if __name__=="__main__":
    for key in TOOLS:
        screen(key)
