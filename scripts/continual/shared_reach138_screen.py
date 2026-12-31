"""Optical prediction diagnostics. Observe through decision only."""
import numpy as np
import json,gzip
from .shared_reach138_cases import ROOT

def features(v,h):
    image=np.array([m for m in h[:3] if m is not None])
    p=np.array(v[4])
    a,y,s,w,t,b,z=image.mean(axis=0)
    x=(a-320.)/105.
    return np.r_[p,x,(y-95.)/105.,s,w,t,z,p[0]+.35*p[3],x+.75*s]

sign=np.array([-1,1,1,-1,1,1.,-1,1,-1,1,1,1,-1,-1])
sy=np.array([-1,1,1,-1,1,1.])

def gram(x,y,L):
    d=(x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T
    return np.exp(-d/(2.*L*L))+.1*x@y.T

def run():
    data=json.load(gzip.open(ROOT/'observations.json.gz'))['rows']
    out=json.load(gzip.open(ROOT/'flight.json.gz'))['rows']
    a=np.array([features(t["public"]["visible"],t["public"]["overhead"]) for t in data])
    y=np.array([t["truth"] for t in out])
    train=np.array([t["index"][0] not in ('2095','2077') for t in data])
    old=np.array([t["estimate"] for t in data])[~train]
    y0=y[~train]
    def report(k,b):
        m=np.abs(y0[:,:2]-b[:,:2])
        missed=(abs(y0[:,0])>.14)&(np.sign(y0[:,0])!=np.sign(b[:,0]))
        hi=(y0[:,1]>1.18)
        print(k,"MAE",m.mean(0).round(3),"p90/99",np.quantile(m,[.9,.99],axis=0).round(3).ravel(),"wrong",missed.sum(),"height",np.sum(hi!=(b[:,1]>1.135)))
    report('old',old)
    x0=np.vstack((a[train],a[train]*sign))
    X=(x0-x0.mean(0))/x0.std(0)
    X[:,[9,11]]*=.3
    xp=(a[~train]-x0.mean(0))/x0.std(0)
    xp[:,[9,11]]*=.3
    target=np.vstack((y[train],y[train]*sy))
    for L in (1.,2.,4.,7.):
        g=gram(X,X,L)
        p=gram(xp,X,L)
        for lam in (.001,.01,.1):
            d=target.mean(0)+p@np.linalg.solve(g+lam*np.eye(len(X)),target-target.mean(0))
            report((L,lam),d)
            if L==4. and lam==.01:
                for k,r in enumerate([t for t in data if t["index"][0] in ('2095','2077')]):
                    if r["index"][0]=='2095' and not r['won']:
                        print(r["index"][2],np.round(np.r_[y0[k,:2],old[k,:2],d[k,:2]],2))
if __name__=='__main__':
    run()
