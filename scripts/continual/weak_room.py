"""CL1997. Offline per-offer search for attainable rises under measured arm responses."""
from pathlib import Path
from time import process_time
import json
import gzip
from hashlib import sha256
import numpy as np

from . import drop_shadow_trial as prior
from .drop_shadow_trial import field
from . import field_rates as motion

c=field.c
ROOT=Path("artifacts/cl1997_weak_room")
PLAN=ROOT/"PROTOCOL.md"
SEED=19970000


def profiles(files):
    pins=prior.pins()
    files.update({*map(Path,pins),Path(__file__),PLAN,Path(motion.__file__)})
    for i in range(6):
        path=prior.ROOT/f"scene-{i}.json.gz"
        files.add(path)
        scene=json.loads(gzip.decompress(path.read_bytes()))
        assert scene["pins"]==pins and scene["flags"]["matched"]==.55
        for j,(p,run) in enumerate(zip(scene["params"],scene["rounds"],strict=True)):
            curve=run["streams"][run["players"]["curve"]["tag"]]["motion"]
            yield 3*i+j,scene["flags"],np.array(p),curve


def issued(rates):
    """Project a population of desired pitch rates onto the original integer envelope."""
    n,h,d=rates.shape
    assert d==3
    ref=np.zeros((n,d))
    v=np.zeros_like(ref)
    commands=np.zeros((n,h,5))
    for k in range(h):
        v=motion.bound(rates[:,k,:],ref,v)
        ref=ref+v
        commands[:,k,1:4]=ref
    return commands


def audit(p,start,stop,u):
    u=np.asarray(u)
    assert u.shape==(60,5)
    assert not u[:,[0,4]].any() and np.max(abs(u))<=34 and np.array_equal(u,u.round())
    if start<stop:
        assert not u[:start].any() and np.all(u[stop:]==u[stop-1])
    else:
        assert not u.any()
    clock=(np.arange(60)>=start)&(np.arange(60)<stop)
    world=c.Court(p)
    dense=world.advance(u[None],dense=True)
    rest=world.advance(np.repeat(u[None,-1:],15,axis=1))
    out,=field.audit.measured(dense,u[None],clock[None],rest)
    out.update(command=u.astype(int).tolist(),decision_ms=None)
    prior.audit.measure(out,p,dense)
    return out


def array_score(x,tape):
    """Smooth support for finding another contact. Authority is the full audit only."""
    batch=len(x)
    q=x[:,:,-1,c.Q]
    # At each of impacts two to four, estimate a ballistic rise, upward speed
    # and contact margin. Suppress credit after a weak return.
    sheet=x.reshape(batch,-1,26)
    i,k=np.nonzero(sheet[:,:,c.CLOSING]>0)
    score=np.zeros(batch)
    if len(i):
        hit=sheet[i,k]
        ordinal=hit[:,c.NUMBER].astype(int)
        active=(ordinal>=2)&(ordinal<=4)
        i=i[active]
        col=ordinal[active]-2
        hit=hit[active]
        heights=np.maximum(0.,hit[:,17])**2/(2*9.81)
        lift=hit[:,c.LIFT]
        values=np.zeros((batch,3))
        values[i,col]=np.minimum(np.clip(heights/.047,0.,1.26),
                                 np.clip((lift+.005)/.062,0.,1.26))
        valid=np.zeros_like(values)
        valid[i,col]=(heights>=.046)&(lift>.050)
        scored=np.cumprod(valid,axis=1)
        margin=np.zeros_like(values)
        margin[i,col]=np.clip(1.-(hit[:,c.RADIUS]/.076)**2,0.,1.)
        score=2.5*scored.sum(1)+1.35*values.min(1)+1.7*values[:,:2].min(1)
        score+=.61*values.sum(1)+.12*margin.sum(1)
    jerk=np.mean(np.diff(q,n=3,axis=1)**2,axis=(1,2))
    dv=np.mean(np.diff(tape,n=2,axis=1)**2,axis=(1,2))
    return score-.003*jerk-.003*dv


def candidates(p,base,seed,rounds,size):
    start,stop=base["start"],base["end"]
    h=stop-start
    assert h>=5 and size%4==0
    rng=np.random.default_rng(seed)
    current=np.diff(np.asarray(base["command"])[start:stop,1:4],axis=0,prepend=np.zeros((1,3)))
    assert np.array_equal(issued(current[None])[0],np.asarray(base["command"])[start:stop])
    elite=np.repeat(current[None],size//4,axis=0)
    best=np.broadcast_to(-np.inf,(len(elite),)).copy()
    world=c.Court(np.repeat(p[None],size,axis=0))
    world.advance(np.zeros((size,start,5)))
    memory=world._data.copy()
    progress=[]
    for turn in range(rounds):
        raw=np.repeat(elite,4,axis=0)
        # Smooth temporal mutations. Common-mode changes redistribute the
        # motion in time, other changes reallocate between joints.
        span=rng.uniform(.65,3.3,size=(size,1,1))
        at=rng.uniform(0.,min(22,h),size=(size,3,1))
        bumps=np.exp(-.5*((np.arange(h)[None,None,:]-at)/span)**2)
        amplitude=rng.normal(size=(size,3,1))+rng.normal(size=(size,3,3))*.55
        raw+=np.swapaxes(bumps,1,2)@amplitude*rng.uniform(.75,5.,size=(size,1,1))
        raw=raw.clip(-10,10)
        raw[0]=current
        tape=issued(raw)
        world._data[:]=memory
        x=world.advance(tape,dense=True)
        score=array_score(x,tape)
        values=np.r_[best,score]
        proposals=np.concatenate((elite,raw))
        # Preserve a distinct set under rounding and limits.
        all_commands=issued(proposals)
        ranking=np.argsort(-values)
        _,indices=np.unique(all_commands[ranking].reshape(len(ranking),-1),axis=0,return_index=True)
        keep=ranking[np.sort(indices)[:size//4]]
        if len(keep)<size//4:
            keep=np.resize(keep,size//4)
        elite,best=proposals[keep],values[keep]
        progress.append([float(best[0]),float(best[-1])])
    out=[]
    for segment in issued(elite):
        command=np.zeros((60,5))
        command[start:stop]=segment
        command[stop:]=segment[-1]
        out.append(audit(p,start,stop,command))
    return out,progress


def choose(d):
    r=d["hits"][1:3]
    # Order the surviving alternatives by actual movement results.
    return (d["power"],d["strict"],min((h[1] for h in r),default=0.) if len(r)==2 else 0.,
            -d["measured"][-1],-d["coast_mm"])


def sweep(p,start,stop,u):
    rows=[]
    for shift in (-10,-5,0,5,10):
        x=p.copy()
        x[120]+=9.81*shift/1000.
        v=audit(x,start,stop,u)
        rows.append(dict(shift=shift,power=v["power"],strict=v["strict"],hits=v["hits"]))
    return rows


def main(rounds=60,size=36):
    files=set()
    for i,flags,p,base in profiles(files):
        path=ROOT/f"reach-{i}.json.gz"
        if path.exists():
            continue
        t=process_time()
        start,stop=base["start"],base["end"]
        control=audit(p,start,stop,base["command"])
        assert all(base[k]==v for k,v in control.items())
        alternatives,progress=[],[]
        if base["active"]:
            alternatives,progress=candidates(p,base,SEED+i,rounds,size)
        finalist=max([control,*alternatives],key=choose)
        result={}
        for name,player in (("curve",control),("teacher",finalist)):
            result[name]=sweep(p,start,stop,player["command"])
        pins={str(k.resolve().relative_to(Path.cwd())):sha256(k.read_bytes()).hexdigest()
              for k in files}
        out=dict(i=i,flags=flags,base=control,teacher=finalist,alternatives=alternatives,
                 history=progress,sweep=result,cpu=process_time()-t,pins=pins)
        with path.open("xb") as f:
            f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))
        print(i,start,stop,base["power"],finalist["power"],[s["power"] for s in result["teacher"]],
              round(out["cpu"],2),flush=True)


if __name__=="__main__":
    main()
