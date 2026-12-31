"""Dense replay for CL2115. The modified load is a separate stress, never a learner."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import grip_cycle115 as lab
from . import field_rates_score as motion
from .grip_cycle115 import blade, c, delivery, play, rig, ROOT, HORIZON

KICK="""
                    if(motor.kind>=2) {
                        auto& spec=blade84::models[motor.kind];
                        double sine=flex/spec.lever;
                        double cosine=std::sqrt(1.-sine*sine);
                        V along0{-n[1]*n[0],1.-n[1]*n[1],-n[1]*n[2]};
                        auto along=along0*(1./std::sqrt(dot(along0,along0)));
                        // dz moves the contact point by jac*dz in the
                        // instantaneous normal. Apply its transpose to J.
                        double jac=(1.+dot(off,along)/spec.lever)/cosine;
                        double share=spec.share;
                        // Keep the corresponding instantaneous two-body
                        // restitution <=1, including very slow late taps.
                        double ratio=std::min(.0027/.200,
                                  (1.-apparent)/((1.+apparent)*jac*jac));
                        motor.blade.inertial_speed+=
                             ratio*jac*(1.+apparent)*approach/share;
                    }
"""


@lru_cache(maxsize=2)
def library(load):
    s=rig.source()
    if load:
        s=rig.earlier.once(s,"ordinal++; hit_time=now;",KICK+"ordinal++; hit_time=now;")
    lib=blade.compile_source(s)
    lib.step87.argtypes=rig.library().step87.argtypes
    lib.size87.argtypes=[]
    lib.size87.restype=ct.c_int
    assert lib.size87()==rig.library().size87()
    return lib


def evaluate(p,k,model,tool,u,load=False):
    w=lab.arena(p,k,model,tool)
    w.lib=library(load)
    return w.advance(u[None],dense=True)


def material(d):
    # Independent equivalent two-body check of the angular kick.
    h=d.reshape(-1,26)
    r=h[h[:,c.CLOSING]>0]
    n=r[:,c.NORMAL]
    along=np.eye(3)[1]-n*n[:,1:2]
    along/=np.linalg.norm(along,axis=1)[:,None]
    y=((r[:,c.BALL]-r[:,c.FACE])*along).sum(1)
    jac=(1+y/.220)/np.sqrt(1-(r[:,c.FLEX]/.220)**2)
    e=r[:,c.APPARENT]
    m=e+(1+e)*(.0027/.200)*jac**2
    return dict(maximum=float(m.max()),limited=np.flatnonzero(m>1).tolist())


def detail(d,u,end):
    # Include the 500 ms beyond last change even if the ball has escaped.
    a=d[0]
    assert end>0 and end+15<=len(a)
    samples=a.reshape(-1,26)
    v=np.diff(samples[:,c.Q],axis=0)/np.diff(samples[:,0,None],axis=0)
    center=samples[:,8]
    held=center[22*end-1:22*(end+15)]
    lo,hi=sorted([held[0],held[-1]])
    beyond=max(held.max()-hi,lo-held.min())
    q=a[:,-1,c.Q]
    hq=q[end-1:end+15]
    return dict(peak_joint=float(np.abs(v).max()*(360/4096)),
                peak_tilt=float(np.rad2deg(np.arcsin(abs(samples[:,18]).max()/.22))),
                peak_face=float(np.rad2deg(np.arccos(np.clip(samples[:,11],-1,1))).max()),
                measured=motion.motion(q[None])[0].tolist(),
                issued=motion.motion(u[None])[0].tolist(),
                held_axes=np.abs(np.diff(hq,axis=0)).sum(axis=0).tolist(),
                held_travel=float(1000*abs(np.diff(held)).sum()),
                held_excess=float(1000*beyond),
                held_peak=float(1000*abs(held-held[0]).max()))


def summarize(d,u,stop,expiry):
    a=d[:,:HORIZON]
    h=c.contacts(a)
    idx=np.flatnonzero(a[...,c.CLOSING].ravel()>0)
    rise=play.lift.common_heights(a,c)
    htime=a.reshape(-1,26)[idx]
    return dict(hits=h.tolist(),clearance=rise,expiry=lab.powers(a[:,:expiry]),
                two=lab.powers(a[:,:60]),all=lab.powers(a),brake=lab.powers(a[:,:stop]),
                flex=htime[:,18].tolist(),side=htime[:,16].tolist(),stop=stop,
                **detail(d,u,stop))


def switches(p,k,model,tool,u,d):
    shifted=np.concatenate([u[:1],u[:-1]])
    delayed=dict(model,delay=model["delay"]+.005)
    load=evaluate(p,k,model,tool,u,True)
    # First passive collision must be exactly unchanged for each release.
    prior=d.reshape(-1,26)
    i=np.flatnonzero(prior[:,c.CLOSING]>0)[0]
    np.testing.assert_array_equal(load.reshape(-1,26)[:i+1],prior[:i+1])
    lag=lab.run(p,k,delayed,tool,u)
    combos=evaluate(p,k,delayed,tool,u,True)
    result=dict(lag=lab.powers(lag),loaded=lab.powers(load),both=lab.powers(combos),
                late=lab.powers(lab.run(p,k,model,tool,shifted)))
    if tool!="rigid":
        result["material"]=material(load)
        result["loaded_lag_material"]=material(combos)
    return result


def panel(tool,rows,search):
    out=[]
    for i in range(8):
        p,k,_,model=lab.source.source(i,160)
        for j,x in enumerate(p):
            r=rows[8*i+j]
            trial=search[8*i+j]
            u=np.zeros((HORIZON,5))
            u[:,1:4]=np.array(trial["command"])
            lab.check(u,r["start"])
            stop=int(np.flatnonzero(np.diff(u,axis=0).any(1)).max(initial=r["start"]-1)+2)
            ext=np.vstack([u,np.repeat(u[-1:],15,axis=0)])
            d=lab.run(x,k,model,tool,ext)
            np.testing.assert_array_equal(d,evaluate(x,k,model,tool,ext))
            record=summarize(d,u,stop,r["end"])
            assert record["all"]==trial["score"]
            changes=switches(x,k,model,tool,u,d)
            # What the earlier actor did on the original nominal optics only.
            before=lab.run(x,k,model,tool,np.array(r["command"],float))
            prior=lab.powers(before[:,:r["end"]])
            if tool=="desk_pitch":
                assert prior==[r["combined"],r["combined50"]]
            out.append(dict(i=i,j=j,start=r["start"],end=r["end"],prior=prior,
                            **record,**changes))
    return out


def table(rows):
    keys=("prior","expiry","two","brake","all","lag","loaded","late","both")
    frac={}
    for key in keys:
        a=np.array([r[key] for r in rows])
        frac[key]=[dict(total=int(z.sum()),median=float(np.median(z)),best=int(z.max()),
                  counts=[int((z>=i).sum()) for i in (1,2,3,4,8)]) for z in a.T]
    return frac


def main():
    t=process_time()
    cpu=0.
    files={Path(__file__),Path(motion.__file__)}
    rows=lab.origins()
    grades={}
    results={}
    for tool in lab.TOOLS:
        src=ROOT/(tool+".json.gz")
        study=delivery.read(src)
        assert study["pins"]==delivery.pins(map(Path,study["pins"]))
        cpu+=study["cpu"]
        files.update({src,*map(Path,study["pins"])})
        a=panel(tool,rows,study["rows"])
        grades[tool]=a
        groups=dict(all=a,constant=a[:32],nonlinear=a[32:],
                    after_pilots=[v for v in a if v["j"] or v["i"] not in (0,4)])
        results[tool]={k:table(v) for k,v in groups.items()}
        print(tool,results[tool]["all"]["all"],round(process_time()-t,2),flush=True)
    log=ROOT/"replay.json.gz"
    delivery.store(log,dict(rows=grades,pins=delivery.pins(files)))
    files.add(log)
    data=dict(results=results,search=cpu,replay=process_time()-t,pins=delivery.pins(files))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
