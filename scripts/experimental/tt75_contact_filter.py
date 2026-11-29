"""Causal ensemble filtering through an optically learned finite table contact.

Contact parameters and tangential impulses are learned from delayed RGB only.
The runtime filter receives timestamps and triangulated camera centers only.
"""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np

from .tt75_dense_fit import DenseFlight
from .tt39_spin import VERTICAL,DRAG,LIFT,SPIN_DECAY,TORQUE

ROOT=Path('artifacts/tt75/contact-learning')
MODEL=ROOT/'contact-model.json'
STEP=1/960


def build(report=ROOT/'public60.json',output=MODEL):
    old=json.loads(report.read_text());source=Path(old['source'])
    if sha256(source.read_bytes()).hexdigest()!=old['source_sha256']:raise ValueError('Changed optical practice')
    # events() estimates both sides of each reversal solely from RGB positions.
    from .tt37_rebound import events,fit
    with np.load(source) as archive:
        public=dict(sensor=archive['sensor'][:,:4].copy(),period=float(archive['period']))
    if public['period']>=1/90:
        table=events(public)
    else:
        sensor=public['sensor'];period=public['period'];count=max(6,round(.1/period));gap=max(2,round((2/60)/period));margin=gap+count-1
        incoming=[];changes=[];height=[]
        for i in range(margin,len(sensor)-margin):
            window=sensor[i-margin:i+margin+1]
            if not np.isfinite(window).all() or not np.allclose(np.diff(window[:,0]),period,atol=1.e-8):continue
            if sensor[i,3]>.87 or sensor[i,3]>=min(sensor[i-1,3],sensor[i+1,3]):continue
            pre=sensor[i-gap-count+1:i-gap+1];post=sensor[i+gap:i+gap+count]
            before,v,a=fit(pre[:,0]-sensor[i,0],pre[:,1:4]);after,w,b=fit(post[:,0]-sensor[i,0],post[:,1:4])
            if v[2]>-.8 or w[2]<.8 or v[1]*w[1]<=.5:continue
            instant=(after[2]-before[2])/(v[2]-w[2])
            if abs(instant)>2*period:continue
            incoming.append(v+a*instant);changes.append(w+b*instant-(v+a*instant)*[1,1,-1])
            height.append((before+v*instant+.5*a*instant**2)[2])
        height=np.asarray(height);keep=abs(height-np.median(height))<.012
        table=dict(rebound_states=np.asarray(incoming)[keep],rebound_delta=np.asarray(changes)[keep])
    rows=[r for r in old['rows'] if r['kind']=='continuous']
    model=dict(schema='tt75_public_finite_contact_v1',source=str(source),
        source_sha256=old['source_sha256'],forecast_report_sha256=sha256(report.read_bytes()).hexdigest(),
        training='Public sensor[:,0:4] only; no native/evaluation arrays or reward labels.',
        force_parameters=[r['parameters'] for r in rows],
        optical_pre_velocity=table['rebound_states'].tolist(),
        optical_tangent_delta=table['rebound_delta'][:,:2].tolist(),
        horizon=max(.1,float(public['period'])*6),
        calibration_band90_m=np.mean([r['band90_m'] for r in rows],axis=0).tolist())
    if output.exists():raise ValueError('Do not replace a frozen learned model')
    output.write_text(json.dumps(model,separators=(',',':'))+'\n')


def advance(x,elapsed):
    if elapsed<=0:return x
    count=max(1,int(np.ceil(elapsed/STEP)));dt=elapsed/count
    def derivative(s):
        out=np.zeros_like(s);p,v,w=s[:,:3],s[:,3:6],s[:,6:9]
        normal=np.where(p[:,2]<s[:,9],np.maximum(0.,np.exp(s[:,10])*(s[:,9]-p[:,2])-np.exp(s[:,11])*v[:,2]),0.)
        tangent=normal[:,None]*s[:,12:14]/np.maximum(.01,s[:,14,None])
        out[:,:3]=v
        out[:,3:6]=VERTICAL-DRAG*np.linalg.norm(v,axis=1)[:,None]*v+LIFT*np.cross(w,v)
        out[:,3:5]+=tangent;out[:,5]+=normal
        out[:,6:9]=-SPIN_DECAY*w+np.c_[tangent,np.zeros(len(s))]@TORQUE.T
        out[:,15]=normal
        return out
    for _ in range(count):
        x+=dt*derivative(x+.5*dt*derivative(x))
    return x


@dataclass
class ContactEstimate:
    time:float
    bounce:float|None
    particles:np.ndarray
    residual:float

    @property
    def posterior(self):return self.particles[:,6:9].std(0,ddof=1)

    @property
    def sigma_p(self):return self.particles[:,:3].std(0,ddof=1)

    @property
    def sigma_v(self):return self.particles[:,3:6].std(0,ddof=1)

    @property
    def contact_probability(self):return float(np.mean(self.particles[:,15]>0))

    def state(self,now):
        x=advance(self.particles.copy(),max(0.,float(now)-self.time)).mean(0)
        return x[:6],x[6:9]


class ContactFlight:
    def __init__(self,period,settings,model=MODEL,sigma=None):
        self.period=period;self.base=DenseFlight(period,settings)
        self.sigma=self.base.sigma.copy() if sigma is None else np.asarray(sigma)
        self.model=json.loads(Path(model).read_text()) if not isinstance(model,dict) else model
        self.parameters=np.asarray(self.model['force_parameters']);self.incoming=np.asarray(self.model['optical_pre_velocity'])
        self.kicks=np.asarray(self.model['optical_tangent_delta'])
        self.velocity_scale=np.maximum(self.incoming.std(0),.1)
        self.bounds=np.column_stack((self.parameters.min(0),self.parameters.max(0)))
        self.reset()

    @property
    def samples(self):return self.base.samples

    def reset(self):
        self.base.reset();self.x=None;self.clock=None;self.last_point=None;self.recent=deque(maxlen=3)
        self.contact_time=None;self.residual=0.;self.rng=np.random.default_rng(75031)

    def clip(self):
        self.x[:,9:12]=np.clip(self.x[:,9:12],self.bounds[:,0],self.bounds[:,1])
        self.x[:,12:14]=np.clip(self.x[:,12:14],self.kicks.min(0),self.kicks.max(0))
        self.x[:,14]=np.maximum(.01,self.x[:,14]);self.x[:,15]=np.maximum(0.,self.x[:,15])

    def ingest(self,now,point):
        now=float(now)
        if (self.clock is not None and now<=self.clock) or (self.last_point is not None and now-self.last_point>.055):
            self.reset()
        self.base.ingest(now,point)
        if self.x is not None and self.clock is not None:advance(self.x,now-self.clock)
        self.clock=now
        if point is None:return
        point=np.asarray(point);self.last_point=now;self.recent.append((now,point.copy()))
        if self.x is None:return
        if len(self.recent)==3:
            observed=(self.recent[-1][1]-self.recent[0][1])/(self.recent[-1][0]-self.recent[0][0])
            predicted=self.x[:,4].mean()
            # Unmodelled paddle reversals are detected from past RGB motion.
            if observed[1]*predicted<0 and min(abs(observed[1]),abs(predicted))>.85:
                self.x=None;self.contact_time=None;return
        self.residual=float(np.linalg.norm(self.x[:,:3].mean(0)-point)/np.sqrt(3))
        anomalies=self.x-self.x.mean(0);positions=anomalies[:,:3]
        cross=anomalies.T@positions/(len(self.x)-1)
        innovation=positions.T@positions/(len(self.x)-1)+np.diag(self.sigma**2)
        gain=np.linalg.solve(innovation,cross.T).T
        noise=self.rng.normal(size=(32,3))*self.sigma
        noise=np.tile(noise,(len(self.parameters),1))
        self.x+=(point+noise-self.x[:,:3])@gain.T
        self.clip()
        if not np.isfinite(self.x).all():self.x=None;self.contact_time=None;return
        if self.contact_time is None and np.mean(self.x[:,15]>0)>=.5:self.contact_time=now

    def initialize(self,now,result):
        (pv,w),estimate=result
        h=float(np.median(self.parameters[:,0]));a=VERTICAL-DRAG*np.linalg.norm(pv[3:])*pv[3:]+LIFT*np.cross(w,pv[3:])
        disc=pv[5]**2-2*a[2]*(pv[2]-h)
        if estimate.bounce is not None or pv[5]>=-.6 or pv[2]<=self.parameters[:,0].max()+self.sigma[2] or disc<0:return
        eta=(-pv[5]-np.sqrt(disc))/a[2] if abs(a[2])>1.e-8 else (h-pv[2])/pv[5]
        if not 0<=eta<=self.model['horizon']:return
        times=np.asarray([t for t,_ in self.samples if t>=now-.14])
        if len(times)<6:return
        spread=np.sum((times-times.mean())**2)
        noise=np.maximum(self.sigma,estimate.residual/np.sqrt(3))
        p_sigma=noise*np.sqrt(1/len(times)+(now-times.mean())**2/spread)
        v_sigma=noise/np.sqrt(spread)
        q=self.rng.normal(size=(32,11));q-=q.mean(0);q=np.linalg.qr(q)[0]*np.sqrt(31)
        initial=np.tile(np.r_[pv,w],(32,1))+q[:,:9]*np.r_[p_sigma,v_sigma,estimate.posterior]
        distance=np.sum(((self.incoming-pv[3:])/self.velocity_scale)**2,axis=1)
        local=self.kicks[np.argsort(distance)[:max(3,int(np.sqrt(len(self.incoming))))]]
        covariance=np.cov(local.T)+np.eye(2)*1.e-8
        kicks=local.mean(0)+q[:,9:11]@np.linalg.cholesky(covariance).T
        self.x=np.zeros((32*len(self.parameters),16))
        self.x[:,:9]=np.tile(initial,(len(self.parameters),1));self.x[:,9:12]=np.repeat(self.parameters,32,axis=0)
        self.x[:,12:14]=np.tile(kicks,(len(self.parameters),1))
        k,c=np.exp(self.x[:,10]),np.exp(self.x[:,11]);restitution=np.exp(-np.pi*c/np.sqrt(np.maximum(1.,4*k-c*c)))
        impact=np.sqrt(np.maximum(.01,self.x[:,5]**2+2*a[2]*(self.x[:,9]-self.x[:,2])))
        self.x[:,14]=(1+restitution)*impact
        self.clock=float(now);self.clip()

    def fit(self,now):
        if self.last_point is None or now-self.last_point>.045:return None
        base=self.base.fit(now)
        if self.x is None and base is not None:self.initialize(now,base)
        if self.x is None:return base
        x=advance(self.x.copy(),max(0.,now-self.clock))
        estimate=ContactEstimate(float(now),self.contact_time,x,self.residual)
        return estimate.state(now),estimate


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('build',))
    parser.add_argument('--report',type=Path,default=ROOT/'public60.json');parser.add_argument('--out',type=Path,default=MODEL)
    args=parser.parse_args();build(args.report,args.out)
