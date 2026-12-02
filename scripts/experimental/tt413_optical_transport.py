"""Factor the measured board map into shoulder rotation and centered joint shape."""
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares

from . import tt395_optical_board as source
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt413_skill_transport')
MODEL=ROOT/'optical-yaw.npz'
RECEIPT=ROOT/'optical-yaw.json'
TINY=1e-9


def rotate(v,a):
    v=np.asarray(v)
    c,s=np.cos(a),np.sin(a)
    result=v.copy()
    result[...,0]=c*v[...,0]-s*v[...,1]
    result[...,1]=s*v[...,0]+c*v[...,1]
    return result


def design(q,mid,scale):
    return source.polynomial((np.atleast_2d(q)[:,1:5]-mid)/scale,3)


def opticfit(a,q,p,n,mid,scale,home):
    angle=a[2]*(q[:,0]-home[0]); pivot=np.r_[a[:2],0.]
    x=design(q,mid,scale)
    y=np.c_[rotate(p-pivot,-angle),rotate(n,-angle)]
    w=solve(x.T@x+.00014*len(x)*np.eye(x.shape[1]),x.T@y,assume_a='pos')
    z=x@w;return w,z,y


def fit():
    ROOT.mkdir(parents=True,exist_ok=True)
    train=[];held=[];files={};home=np.array(_read(source.SOURCE)['ready'])
    for i in source.FOLDS:
        p=source.ROOT/f'optical-calibration-{i}.npz';files[str(p)]=_hash(p)
        with np.load(p) as z:q=z['q'];y=z['pose']
        (held if i in source.HOLD else train).append((q,y))
    tr=np.concatenate([q for q,p in train]);y=np.concatenate([p for q,p in train]);qv=np.concatenate([q for q,p in held]);yv=np.concatenate([p for q,p in held])
    mid=np.median(tr[:,1:5],axis=0);scale=np.maximum(.15,np.std(tr[:,1:5],axis=0))
    def fit_one(weight):
        def residual(a):
            _,z,yz=opticfit(a,tr,y[:,:3],y[:,3:],mid,scale,home)
            return ((z-yz)*np.r_[[1.]*3,[weight]*3]).ravel()
        ans=[least_squares(residual,[0.,-1.75,sgn],max_nfev=30,
                     bounds=([-1.5,-2.8,-1.65],[1.5,-.8,1.65])) for sgn in (-1.,1.)]
        a=min(ans,key=lambda d: (d.fun@d.fun)).x
        w,*_=opticfit(a,tr,y[:,:3],y[:,3:],mid,scale,home)
        m=YawMap(dict(pivot=np.r_[a[:2],0.],slope=a[2],mid=mid,scale=scale,home=home,w=w))
        pred=m.predict(qv);err=np.linalg.norm(pred[:,:3]-yv[:,:3],axis=1)*1000
        deg=np.rad2deg(np.arccos(np.clip((pred[:,3:]*yv[:,3:]).sum(axis=1),-1,1)))
        qlist=lambda x:np.quantile(x,[.5,.9,.95]).tolist()
        audit=dict(normal_weight=weight,position_mm=qlist(err),normal_deg=qlist(deg),
                   pivot=m.pivot.tolist(),radians_per_encoder_rad=float(m.slope))
        return audit,m
    choices=[fit_one(v) for v in (.11,.24)]
    best,model=min(choices,key=lambda x:x[0]['position_mm'][1]+x[0]['normal_deg'][1])
    qall=np.concatenate((tr,qv));yall=np.concatenate((y,yv))
    params=np.r_[model.pivot[:2],model.slope]
    model.w,*_=opticfit(params,qall,yall[:,:3],yall[:,3:],mid,scale,home)
    np.savez_compressed(MODEL,pivot=model.pivot,slope=model.slope,mid=mid,scale=scale,home=home,w=model.w,
                        lower=np.quantile(qall,[.005],axis=0)[0],upper=np.quantile(qall,[.995],axis=0)[0])
    _write(RECEIPT,dict(calibration_releases=list(source.FOLDS),validation=sorted(source.HOLD),files=files,
                        model_sha256=_hash(MODEL),results=[q for q,_ in choices],selected=best,
                        optical_releases=len(train)+len(held),
                        mechanism='Estimate yaw slope and pivot with ridge polynomial shape conditioned on other actual joint encoders,'
                                  ' with only passive recorded optical paddle-center and orientation labels.'))
    print('TT413 factorization',best,flush=True)


class YawMap:
    def __init__(self,s=MODEL):
        if isinstance(s,Path):
            with np.load(s) as data:s=dict(data)
        self.data=s
        self.pivot,self.slope,self.mid,self.scale,self.home,self.w=(s[k] for k in ('pivot','slope','mid','scale','home','w'))

    def predict(self,q):
        q=np.atleast_2d(q); angle=self.slope*(q[:,0]-self.home[0])
        z=design(q,self.mid,self.scale)@self.w
        p=rotate(z[:,:3],angle)+self.pivot;n=rotate(z[:,3:],angle)
        return np.c_[p,n/np.maximum(TINY,np.linalg.norm(n,axis=1)[:,None])]


if __name__=='__main__':fit()
