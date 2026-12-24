"""CL779. Teach individual joint decisions in empty air under an acquired response."""
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import LinearConstraint, minimize

ROOT=Path('artifacts/cl779_free_motion')
W=np.asarray([a['w'] for a in json.loads(Path('artifacts/cl770_response_population/prior.json').read_text())])
FILTERS=np.asarray(json.loads(Path('artifacts/cl758_table_tool/prior.json').read_text()))
TAPS=np.diff(FILTERS.mean(axis=0),prepend=0.,append=0.)
TAPS[0]+=1
LEVER=np.array([-4.935509953355506,-5.402940663393266,-4.153562072358399])
LIFT=np.asarray([np.convolve(a,TAPS)*l*.03 for a,l in zip(W,LEVER,strict=True)])
STEP=360/4096
CENTERS=np.arange(14)


def position(age):
    return np.clip(age[:,None]-np.arange(W.shape[1]),0.,1.)@W.T


def velocity(age):
    return np.maximum(0.,1-np.abs(age[:,None]-np.arange(LIFT.shape[1])-.5))@LIFT.T


def teach(h,ref,pitch,speed):
    n=int(np.ceil(h))
    age=h-np.arange(n)
    a=np.vstack([position(age).ravel()/.8,velocity(age).ravel()/.04])
    eye=np.eye(3*n)
    total=np.kron(np.tril(np.ones((n,n))),np.eye(3))
    d=eye-np.eye(3*n,k=-3)
    mat=np.vstack([a,.36*d,.15*eye,.25*total[-3:]])
    y=np.r_[(pitch-ref.sum())/.8,speed/.04,np.zeros(6*n),-.25*ref]
    old=np.tile(ref,n)
    limits=LinearConstraint(total,-34*STEP-old,34*STEP-old)
    def loss(x):
        residual=mat@x-y
        return .5*residual@residual,mat.T@residual
    fit=minimize(loss,np.zeros(3*n),jac=True,method='SLSQP',bounds=[(-8*STEP,8*STEP)]*(3*n),
                 constraints=limits,options=dict(ftol=1e-6,maxiter=120))
    if not fit.success:
        raise ValueError(fit.message)
    refs=np.vstack([ref,(old+total@fit.x).reshape(n,3)])
    return np.floor(refs/STEP+.5)*STEP


def examples(rng,count):
    data=[]
    for i in range(count):
        h=rng.uniform(5.,13.)
        ref=rng.integers(-17,18,3)*STEP
        pitch=rng.uniform(-3.,3.)
        speed=rng.uniform(-.4,.4)
        goals=teach(h,ref,pitch,speed)
        delta=np.diff(goals,axis=0)
        assert np.max(abs(goals))<=34*STEP and np.max(abs(delta))<=8*STEP
        last=ref
        for j,v in enumerate(delta):
            q=ref+(delta[:j]*position(j-np.arange(j))).sum(axis=0)
            q=np.floor(q/STEP+.5)*STEP
            u=goals[j]
            prev=delta[j-1] if j else np.zeros(3)
            data.append(np.r_[j,h-j,pitch,speed,u,q,prev,q-last,v])
            last=q
    return np.array(data)


def features(data,proj):
    j,h,p,s=data[:,:4].T
    u,q,du,dq=np.split(data[:,4:16],4,axis=1)
    x=np.column_stack([np.ones(len(data)),h/10,p/3,s/.3,u/2,(q-u)/1.5,du/.7,dq/.5])
    return np.column_stack([x,np.tanh(x@proj.T)])


def fit(data,proj):
    x=features(data,proj)
    dist=abs(data[:,1,None]-CENTERS)
    coeff=[]
    for d in dist.T:
        w=np.maximum(0.,1.-d/1.5)
        coef=np.linalg.solve((x.T*w)@x+.25*np.eye(x.shape[1]),(x.T*w)@data[:,-3:])
        coeff.append(coef)
    return np.array(coeff)


def predict(data,proj,coeff):
    x=features(data,proj)
    h=np.clip(data[:,1],0.,13.)
    w=np.maximum(0.,1.-abs(h[:,None]-CENTERS))
    return np.einsum('ni,nj,ijk->nk',w,x,coeff)


def evaluate(data,proj,coeff):
    pred=predict(data,proj,coeff)
    baseline=np.mean(abs(data[:,-3:]),axis=1)/STEP
    error=np.mean(abs(data[:,-3:]-pred),axis=1)/STEP
    result={}
    for k,take in [('all',data[:,0]>=0),('first',data[:,0]==0),('fast',abs(data[:,3])>=.3)]:
        result[k]=dict(n=int(take.sum()),error=float(error[take].mean()),hold=float(baseline[take].mean()),
                       reduction=float(1-error[take].mean()/baseline[take].mean()))
    return result


if __name__=='__main__':
    start=process_time()
    rng=np.random.default_rng(779)
    proj=rng.normal(0.,.5,(64,16))
    train=examples(rng,1024)
    test=examples(rng,128)
    coeff=fit(train,proj)
    stats=dict(training=len(train),held=evaluate(test,proj,coeff))
    print(stats)
    assert stats['held']['all']['reduction']>=.4
    policy=dict(projection=proj.tolist(),weights=coeff.tolist())
    (ROOT/'inverse.json').write_text(json.dumps(policy,allow_nan=False,separators=(',',':'))+'\n')
    (ROOT/'fit.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print('CPU',process_time()-start)
