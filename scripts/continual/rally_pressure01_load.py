"""CL2101. Move from the observed arm while a prior reference is still descending."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
from . import rally_pressure01_support as support
from .rally_pressure01_support import ROOT,stage,actor,live,fit,motor,study

PLAN=ROOT/"LOAD.md"
PILOT=ROOT/"load.json.gz"


def eligible(q,ref,f):
    return np.linalg.norm(np.minimum(ref[1:3]-q[1:3],0.))>.20 and f[1]>1.08


def profile(z,f,k,q,ref,u,limits,lag,loaded):
    if not loaded:
        return motor.rates(z,f,k,ref,u,limits,lag)
    step,lo,hi=limits
    # Pay off the descending reference while targeting the observed arm.
    base=motor.rates(z,f,k,q,u,limits,lag)
    t=np.clip(np.arange(len(base)+1)/6.,0.,1.)
    desired=q+np.vstack((np.zeros(5),np.cumsum(base*step,axis=0)))
    desired+=(1.-t*t*(3.-2.*t))[:,None]*(ref-q)
    return np.clip(np.diff(np.clip(desired,lo,hi),axis=0)/step,-.8,.8)


class Stroke:
    def __init__(self,body,maps,student,limits,lag,forecast,x,mode):
        self.body,self.maps,self.student=body,maps,student
        self.limits,self.lag,self.f=limits,lag,np.array(forecast)
        self.x,self.mode=x,mode
        self.q,self.ref=[],[]
        self.info=[]
        self.last=np.zeros(5)

    def __call__(self,k,q,ref):
        if k>=46:
            return np.zeros(5)
        assert k==len(self.q)
        q,ref=np.array(q[:5]),np.array(ref[:5])
        self.q.append(q)
        self.ref.append(ref)
        if k==0 or (k==8 and self.mode!="once"):
            if k==0:
                s=dict(k=k,q=q,dq=np.zeros(5),lag=ref-q)
                f=self.f
            else:
                s=live.eye.read(self.body,self.f,self.x[:k+1],self.q,self.ref,k)
                _,f=live.pulse(self.body,self.maps[k],s)
            x,side=actor.prior.inertial(s,f)
            out=self.student.read(x,side)
            self.info.append(dict(at=k,f=f,side=side,x=x,**out))
            self.tail=profile(out["goal"],f,k,q,ref,self.last,self.limits,self.lag,self.mode!="ref")
            self.at=k
        self.last=self.tail[k-self.at]
        return self.last


def run():
    from . import rival_symmetry_match as match,rival_floor_shadow as geometry
    files={Path(geometry.__file__),PLAN,Path(__file__),support.PILOT}
    body,maps,lag,student=study.prepare(files)
    roles=("once","ref","paid")
    rows=[]
    with match.native(files) as court:
        for panel in stage.DEV:
            memory=deepcopy(maps)
            for meta,p,state,tape,obs in stage.stream(panel,files,cuts=True):
                q,ref=p["q"][0],p["ref"][0]
                if eligible(q,ref,p["f"]):
                    assert len(p["x"])>8
                    def build(name):
                        return Stroke(body,memory,student,court.limits,lag,p["f"],p["x"][:9],name)
                    policies={name:build(name) for name in roles}
                    batch={"archive":match.env.fixed(tape),**policies}
                    values=court.run(state,batch)
                    archive=values["archive"]
                    grade=archive["grades"][0]
                    assert (meta["won"],meta["hit"])==(grade["win"],grade["hit"])
                    n=min(len(obs),len(archive["q"]))
                    np.testing.assert_allclose(archive["q"][:n],p["q"][:n] if len(p["q"])>=n
                                               else [o[2] for o in obs[:n]],atol=1.e-7,rtol=0.)
                    geometry.measure(court,state,values,46)
                    issues={}
                    for name,policy in policies.items():
                        issues[name]=policy.info
                        current=values[name]
                        g=current["grades"][0]
                        if g["hit"]:
                            assert g["approach"][0]*60.>8.
                        fresh=build(name)
                        r=ref.copy()
                        for k,a in enumerate(current["q"][:46]):
                            u=fresh(k,a,r)
                            np.testing.assert_allclose(u,current["tape"][k],atol=1.e-8,rtol=0.)
                            r=np.clip(r+court.limits[0]*u,*court.limits[1:])
                    rows.append(dict(**meta,matched=n,delta=ref-q,forecast=p["f"],issued=issues,
                                results=values,roles={name:name for name in batch}))
                    print(meta["index"],"".join(("!" if r["clearance"]["negative"] else "")+
                          ("W" if r["grades"][0]["win"] else "h" if r["grades"][0]["hit"]
                           else "-") for r in values.values()),round(study.history.cpu(),2),flush=True)
                fit.learn(body,memory,p)
        study.save(PILOT,files,rows=rows,checks=court.checks,limits=court.limits,roles=roles)


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    run()
