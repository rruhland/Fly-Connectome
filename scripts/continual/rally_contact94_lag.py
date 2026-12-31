"""CL2094. Learn the servo's impulse response from public histories."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

from . import rally_contact94_score as score
from .rally_contact94_score import ROOT,trial,checked,save,history
from .rally_contact94_trial import model,streams

PLAN = ROOT/"EFFECT.md"
OUTPUT = ROOT/"response.json.gz"


def features(q,v,w,gap,u):
    h = (q-[0.,-1.15,-1.1,.8,-.7367])/.85
    v,w,gap,u = [r/.04 for r in (v,w,gap,u)]
    a = np.column_stack((v,w,gap,u,np.tanh(gap),np.tanh(gap+u-v),
                         np.tanh((gap+u-1.5*v)*2.),np.tanh(v*4.),abs(v)*v))
    b = (a[:,:20,None]*h[:,None,:]).reshape(len(a),-1)
    c = np.column_stack((abs(gap)*gap,abs(u)*v,abs(v)*u,np.tanh(4*(gap+.6*u-1.25*v))))
    return np.column_stack((np.ones(len(q)),a,h,b,c))


@dataclass
class Response:
    weights: np.ndarray

    @classmethod
    def learn(cls,plays):
        keys,labels=[],[]
        for p in plays:
            q,r=p["q"],p["ref"]
            v = np.diff(q,axis=0)
            keys.append(features(q[2:-1],v[1:-1],v[:-2],r[2:-1]-q[2:-1],np.diff(r,axis=0)[2:]))
            labels.append(v[2:])
        x,y=np.vstack(keys),np.vstack(labels)
        coef = np.linalg.solve(x.T@x+np.eye(x.shape[1])*.45,x.T@y)
        return cls(coef)

    def delta(self,q,r,start,shifts):
        """Practice only. Transport the rate difference about the measured history."""
        n = min(len(q)-start,len(shifts[0]))
        dim = len(shifts)
        change = np.zeros((dim,len(q),5))
        for j,k in enumerate(range(start,start+n-1)):
            a = q[k-2:k+1]+change[:,k-2:k+1]
            v = np.diff(a,axis=1)
            gap = r[k]+shifts[:,j]-a[:,2]
            u = r[k+1]-r[k]+shifts[:,j+1]-shifts[:,j]
            dy = features(a[:,2],v[:,1],v[:,0],gap,u)@self.weights
            change[:,k+1] = change[:,k]+np.clip(dy,-.063,.063)-np.clip(dy[0],-.063,.063)
        return change


def learn(files):
    body = trial.archive.ingredients(files)
    files.update([PLAN,Path(__file__),Path(score.__file__)])
    checked(score.DEVELOP,files)
    plays = [s for _,s,*_ in streams("earlier",files)]
    return body,Response.learn(plays)


def inspect():
    files=set()
    body,dynamics=learn(files)
    data=checked(trial.DEVELOP,files)
    step,lo,hi = np.asarray(data["limits"])
    details=[]
    for row,case in zip(data["rows"],streams("next",files),strict=True):
        meta,p,_,tape,_ = case
        assert meta["index"]==row["index"]
        if row["roles"]["large"]=="archive":
            continue
        t = row["issued"]["large"]["at"]
        z = model.label(body,p["x"],p["q"])
        if z is None or z["contact"]<t+2:
            continue
        a,b = [score.value(row,k) for k in ("archive","large")]
        n = min(len(p["q"]),len(a["q"]),len(b["q"]),int(z["contact"])+1,t+12)
        q = np.asarray(a["q"])[:n]
        y = np.asarray(b["q"])[:n]-q
        shift = np.zeros((2,n-t,5))
        for j in range(t,n-1):
            u = np.array([a["tape"][j],b["tape"][j]])
            ref = np.clip(p["ref"][j]+shift[:,j-t]+u*step,lo,hi)
            shift[:,j+1-t]=ref-ref[0]
        change = dynamics.delta(q,p["ref"][:n],t,shift)[1]
        details.append(dict(index=row["index"],measured=y[-1],position=shift[1,-1],estimated=change[-1],
                       clock=z["contact"]-t,steps=n-1-t,winning=meta["won"]))
    summary={}
    for k in ("position","estimated","none"):
        errors = np.array([np.linalg.norm(np.subtract(r["measured"],r.get(k,np.zeros(5)))) for r in details])
        summary[k]=[np.mean(errors),np.median(errors),np.percentile(errors,90)]
    print(len(details),summary, history.cpu())
    save(OUTPUT,files,weights=dynamics.weights,summary=summary,rows=details)


if __name__=="__main__":
    inspect()
