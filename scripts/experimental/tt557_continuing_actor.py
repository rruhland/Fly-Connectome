"""A clock-local analytical reward learner using only ordinary public feedback."""
import numpy as np

from . import tt555_predictive_state as feature
from . import tt537_dense_streaks as court

BASE=court.C.servo.phase.Player
D=len(feature.packet(None,np.zeros(6),np.zeros(6),None,None))+1
GAMMA=.72
NOISE=.73
DURATION=3
RATE=.22
NORM_CAP=.28
ANCHOR=.41
STEP=.070
MEMORY=.95
BASELINE=1.52


def encode(x,q,ref,old,u):
    s=feature.packet(x,q,ref,old,u)
    return np.r_[1.,np.tanh(s)]


class State:
    def __init__(self, saved=None):
        w=saved or {}
        self.W=np.array(w.get('W',np.zeros((5,D))))
        self.fisher=np.array(w.get('fisher',np.eye(D)))
        self.b0=float(w.get('b0',BASELINE))
        self.n=int(w.get('n',0));self.steps=int(w.get('steps',0))

    def dump(self):
        return dict(W=self.W.tolist(),fisher=self.fisher.tolist(),b0=self.b0,n=self.n,steps=self.steps)

    def update(self, loss,anchors):
        if not loss:return dict(n=0,step=0.)
        score=[]
        info=[]
        rewards=[]
        for row in loss:
            e=row['epochs']
            features=np.asarray([v['feature'] for v in e])
            noise=np.asarray([v['noise'] for v in e])
            y=float(row['objective'])
            score.append(np.clip(y-self.b0,-1.7,1.7)*(noise.T@features)/(NOISE*np.sqrt(len(e))))
            info.append(features.T@features/(len(e)*NOISE**2))
            rewards.append(y)
        self.fisher=MEMORY*self.fisher+(1.-MEMORY)*np.mean(info,axis=0)
        step=np.linalg.solve(self.fisher+.16*np.eye(D),np.mean(score,axis=0).T).T
        propose=STEP*step
        drift=np.max(np.abs(anchors@propose.T))
        if drift>.055:propose*=.055/drift
        W=self.W+propose
        amplitude=np.max(abs(anchors@W.T))
        if amplitude>ANCHOR:W*=ANCHOR/amplitude
        self.n+=len(loss)
        self.steps+=1
        self.b0=.94*self.b0+.06*float(np.mean(rewards))
        actual=float(np.linalg.norm(W-self.W))
        self.W=W
        return dict(n=len(loss),step=actual,adv_mean=float(np.mean(rewards)),b0=self.b0,
                    anchor_peak=float(np.max(np.abs(anchors@self.W.T))))


class Actor:
    def __init__(self,W,root_seed,point,whitening,explore):
        self.body=BASE('phased')
        self.W=np.asarray(W)
        self.whitening=np.asarray(whitening)
        self.explore=explore
        self.root_seed=root_seed;self.point=point
        self.prev_q=None;self.prev_u=None
        self.tick=0;self.open_window=None;self.last_epoch=None;self.epoch=0;self.arm_next=True
        self.windows=[]

    def command(self,x,q,ref,stride,lo,hi):
        t=self.tick;self.tick+=1
        f=encode(x,q,ref,self.prev_q,self.prev_u)
        parent=self.body.command(x,q,ref,stride,lo,hi)
        if x is not None and x[4]>.80 and x[1]>-.26:
            self.arm_next=True;self.open_window=None;self.last_epoch=None
        admissible=x is not None and x[4]<-1.10 and -1.55<x[1]<-.47
        if admissible and self.arm_next:
            self.arm_next=False;self.epoch=0
            self.open_window=dict(t=t,visual=len(self.windows),feature=f.tolist(),
                                  packet=np.asarray(x).tolist(),epochs=[],changed=0,peak=0.)
            self.windows.append(self.open_window)
        out=parent.copy()
        if admissible and self.open_window is not None:
            w=self.open_window
            if self.last_epoch is None or t-self.last_epoch['t']>=DURATION:
                # A ticket depends on the shared enrolled seed and a causal
                # camera window/epoch ordinal, not on score or collision.
                oracle=np.random.default_rng(np.random.SeedSequence([self.root_seed,self.point,w['visual'],self.epoch]))
                noise=oracle.normal(size=5) if self.explore else np.zeros(5)
                z=self.W@f+NOISE*noise
                self.last_epoch=dict(t=t,feature=f.tolist(),noise=noise.tolist(),action=z.tolist(),material=0,delta=[])
                w['epochs'].append(self.last_epoch);self.epoch+=1
            a=self.last_epoch
            if any(a['action']):
                correction=RATE*(self.whitening@np.tanh(a['action']))
                correction*=min(1.,NORM_CAP/max(.001,np.linalg.norm(correction)))
                raw=parent[:5]+correction
                out[:5]=np.clip(raw,np.maximum(-.8,(lo-ref)[:5]/stride[:5]),np.minimum(.8,(hi-ref)[:5]/stride[:5]))
                delta=out[:5]-parent[:5]
                peak=float(max(abs(delta)));w['peak']=max(w['peak'],peak)
                w['changed']+=int(peak>=.02);a['material']+=int(peak>=.02)
                a['delta'].append(delta.tolist())
        self.prev_q=np.asarray(q).copy();self.prev_u=out.copy()
        return out


def settle(point,windows):
    """Assign training credit from only official public scores and optical windows."""
    paid=list(point['counted_times'])
    end=float(point['point_end'])
    if sorted(paid)!=paid or any(t>end+1.e-9 for t in paid):
        raise ValueError('Bad public award timestamp order')
    boundaries=list(paid)
    R=[1.]*len(paid)
    if point['reason']=='arm_fault':
        boundaries.append(end)
        R.append(0.)
    for q in windows:q['disposition']='no_public_score_interval'
    data=[]
    start=-1.e-7
    for i,stop in enumerate(boundaries):
        family=[r for r in windows if start<r['t']/60.<=stop+1.e-9]
        start=stop
        if len(family)!=1:
            for r in family:r['disposition']='ambiguous_only_not_learned'
            continue
        r=family[0]
        r['public_interval']=i
        r['actual_credit']=R[i:i+3]
        r['objective']=sum(GAMMA**k*v for k,v in enumerate(r['actual_credit']))
        r['disposition']='actual'
        if r['epochs']:data.append(r)
    return data
