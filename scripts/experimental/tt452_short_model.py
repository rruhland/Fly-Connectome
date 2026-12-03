"""Learn short public sensorimotor transitions, not scores for a motor menu."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt395_optical_board as optical
from . import tt444_conditional_prior as previous
from . import tt446_late_footprint as early
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt452_short_model')
PLAN=ROOT/'fit-protocol.json'
MOD=ROOT/'model.npz'
METRICS=ROOT/'forecast.json'
DOC=Path('artifacts')
SOURCES=tuple(DOC/d/f for d,f in (
    ('tt439_branchless_revision','practice-frozen.json.gz'),('tt439_branchless_revision','held-frozen.json.gz'),
    ('tt441_independent_receives','practice.json.gz'),('tt441_independent_receives','held-empty.json.gz'),
    ('tt442_task_transport','physical-transport.json.gz'),('tt446_late_footprint','public-contrasts.json.gz'),
    ('tt449_advantage_field','development/entry.json.gz'),
    ('tt449_advantage_field','development/plus.json.gz'),('tt449_advantage_field','development/minus.json.gz'),
))
SEED=4521203
LAGS=(3,5,8)
MIN_Y,MAX_Y=-1.27,-.73
BOARD=None
STEPS=np.array([.065,.060,.065,.070,.070])


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):raise ValueError('Changed sealed observation source or fit')
        return p
    p=dict(schema='tt452-action-conditioned-short-model',inputs={str(f):_hash(f) for f in
           (*SOURCES,Path(__file__),optical.MAP,previous.PLAN)},horizons=LAGS,seed=SEED,
           data='Current/past stereo, observed encoders, issued rates and own references. Retain missed and touched-fault transitions. '
                'Use only official return/point events to label powered continuation and no native strike/pose in fit.',
           split='Whole raw recording: mod5==2 validation, mod5==4 audit, others train. All roles of a raw source stay together.',
           rollout='Learn next encoder displacement using actual previous joint rate, reference lag and issued action. '
                   'Fit direct multi-horizon inbound camera increments relative to constant-velocity public observation baseline. '
                   'Near-impact/imminent blind states are never used as factual inward targets for these horizons.',
           gate='Require 5-tick signs of real matched lateral action effects on at least six independent input groups and '
                'lower normalized RMS than no effect, plus lower factual body and optic position error than factual baselines. '
                'A separate reach-value readout must rank actual-powered changed pairs better than chance on disjoint releases. '
                'Outcome mismatch on earned effects is not rescued by an accurate body forecast.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    return p


def board():
    global BOARD
    if BOARD is None:BOARD=optical.BodyMap()
    return BOARD


def sensor(s):
    return [[x['tick'],x['camera'],x['q'],x['ref'],x['u']] for x in s]


def full_labels(e):
    return early.plain_referee(e)


def pack(s):
    j=np.asarray([z[0] for z in s]);x=np.asarray([z[1] if z[1] is not None else [np.nan]*6 for z in s]);q,r,u=tuple(np.asarray([z[i][:5] for z in s]) for i in (2,3,4));
    if not np.all(np.diff(j)==1):raise ValueError('Clock loss before fitting public transitions')
    v=np.r_[np.zeros((1,5)),np.diff(q,axis=0)];return j,x,q,r,u,v


def full_games(doc,kind):
    for i,r in enumerate(doc['rows']):
        if kind==0:
            s=[list(x)+[u] for x,u in zip(r['public'],r['actions'],strict=True)]; ident=r['id']
        elif kind==1:
            r=r['baseline'] if 'baseline'in r else r;s=r['controls'];ident=r['id']
        else:
            from .tt449_advantage_field import sensor as wide_sensor
            s=[list(x[:4])+[u] for x,u in zip(wide_sensor(r),r['actions'],strict=True)];ident=r['shot']['id']
        yield ident,r['events'],s


def corpus():
    full=[]; paired=[]
    for i,f in enumerate(SOURCES):
        a=_read(f)
        if i not in (4,5):full.extend(full_games(a,0 if i<2 else 1 if i<4 else 2))
        if i==2:
            for r in a['rows']:
                b=r['baseline']; origin=b['controls']; F,N,E=full_labels(b['events'])
                for c in r['receipts']:
                    clock=c['tick'];leg=c['leg']
                    if leg>=len(F):raise ValueError('Public receipt not graded')
                    stop=F[leg+1] if leg+1<len(F) else E[-1]
                    pay=bool(any(F[leg]<x<stop for x in N));power=pay and leg+1<len(F)
                    base=('base',pay,power,origin[max(0,clock-2):int(min(clock+39,stop))]);opts=[]
                    for k,z in c['alternatives'].items():
                        opts.append((k,bool(z['paid']),bool(z['power']),sensor(z['sensor'])[:40]))
                    paired.append((b['id'],f'441/{leg}', [base,*opts]))
        if i==4:
            for r in a['rows']:
                c=r['case'];paired.append((c['id'],f"442/{c['leg']}",[(x['role'],x['paid'],x['answer'],x['tape'][:41]) for x in r['native']]))
        if i==5:
            for c in a['rows']:
                for ph in c['phases']:
                    def item(r):return str((r['axis'],r['sign'])),r['paid'],r['answered'],r['controls'][:41]
                    paired.append((c['source_id'],f"446/{c['source_receive']}/{ph['phase']}",[item(ph['control']),*(item(r) for q in ph['pairs'] for r in q)]))
    return full,paired


def body_feature(q,r,v,u,old,c):
    p=np.clip((q-c)/.55,-3,3); lag=(r-q)/.12;rate=v/.070
    return np.concatenate([np.ones((*p.shape[:-1],1)),p,lag,rate,u,old,p*lag,p*rate,p*u,.45*lag*abs(lag)],axis=-1)


def move_feature(x,odd):
    p=(x-np.array([0.,-1.08,.92,0.,-3.7,0.]))/np.array([.33,.32,.25,1.1,1.15,2.7])
    return np.c_[np.ones(len(p)),p,p*p,p[:,1:2]*p[:,4:6],np.asarray(odd).reshape(-1,1)]


def normalized_fit(X,Y,g,l2):
    _,j,m=np.unique(g,return_inverse=True,return_counts=True)
    w=len(j)/len(m)/m[j]
    return np.linalg.solve(X.T@(w[:,None]*X)+l2*np.eye(X.shape[1]),X.T@(w[:,None]*Y))


def split(src):return 'held' if src%5==4 else 'validation' if src%5==2 else 'train'


def windows(z,h):
    j,x,q,r,u,v=z;n=len(x)-h
    a=np.arange(2,n)
    if len(a)<=0:return a
    p=x[a];y=x[a+h]
    use=np.isfinite(p).all(1)&np.isfinite(y).all(1)&(p[:,1]>MIN_Y)&(p[:,1]<MAX_Y)&(p[:,4]<-1.)&(y[:,4]<-.80)
    # Do not extrapolate a later unrelated received ball or an outgoing reflection.
    use &= (y[:,1]<p[:,1]-.025)&(y[:,1]>-1.67)
    return a[use]


def train(full,paired):
    X=[];Y=[];g=[];fx={h:([],[],[]) for h in LAGS};c=optical.BodyMap().mean
    all_tapes=[(i,pack(s)) for i,_,s in full]
    all_tapes.extend((i,pack(z[3])) for i,_,zz in paired for z in zz if len(z[3])>10)
    for i,z in all_tapes:
        if split(i)!='train':continue
        tick,x,q,r,u,v=z
        m=np.arange(2,len(q)-1);m=m[(abs(v[m]).max(1)>.003)|(abs(u[m]).max(1)>.04)]
        if len(m):
            X.append(body_feature(q[m],r[m],v[m],u[m],u[m-1],c));Y.append(v[m+1]);g.extend([i]*len(m))
        for h in LAGS:
            j=windows(z,h)
            if len(j):
                s,t,w=fx[h];s.append(move_feature(x[j],tick[j]%2));t.append(camera_residual(x[j],x[j+h],h));w.extend([i]*len(j))
    b=normalized_fit(np.concatenate(X),np.concatenate(Y),np.asarray(g),.30)
    a={h:normalized_fit(np.concatenate(s),np.concatenate(t),np.asarray(w),.20) for h,(s,t,w) in fx.items()}
    return Motion(c,b,a),dict(moving_body_rows=len(g),body_releases=len(set(g)),inward_horizon_rows={h:len(x[2]) for h,x in fx.items()})


def camera_baseline(x,h):
    # Extrapolate the public packet, not any externally supplied bounce/strike.
    z=x.copy();z[:,:3]+=h/60.*z[:,3:];return z


def camera_residual(x,target,h):return target-camera_baseline(x,h)


class Motion:
    def __init__(self,c,b,a):self.c,self.b,self.a=c,b,a
    def camera(self,x,tick,h):return camera_baseline(x,h)+move_feature(x,np.asarray(tick)%2)@self.a[h]
    def move(self,q,r,v,old,ref_and_commands):
        for ref,u in ref_and_commands:
            v=body_feature(q,ref,v,u,old,self.c)@self.b
            q=q+v;old=u
        return q,v
    def body(self,z,j,h):
        tick,x,q,r,u,v=z
        return self.move(q[j],r[j],v[j],u[j-1],[(r[j+k],u[j+k]) for k in range(h)])
    def virtual(self,q,r,v,last,commands,stride,lo,hi):
        for u in commands:
            u=np.clip(u,np.maximum(-.8,(lo-r)/stride),np.minimum(.8,(hi-r)/stride))
            v=body_feature(q,r,v,u,last,self.c)@self.b
            q=q+v;r=np.clip(r+u*stride,lo,hi);last=u
        return q,v


def realized(z,k):
    j,x,q,r,u,v=z
    return task(x[k],q[k],v[k])


def normal_dirs(poses):
    normal=poses[:,3:]*np.where(poses[:,4:5]<0,-1.,1.)
    side=np.cross(normal,[0.,0.,1.]);side/=np.maximum(1.e-5,np.linalg.norm(side,axis=-1,keepdims=True))
    up=np.cross(side,normal)
    return np.stack((side,up,normal),axis=1)


def task(x,q,v):
    # Encode reached configuration in calibrated blade frame. No target position is given.
    x,q,v=np.atleast_2d(x),np.atleast_2d(q),np.atleast_2d(v)
    p=board().predict(q);old=board().predict(q-v);a=normal_dirs(p)
    proj=lambda delta: np.einsum('njk,nk->nj',a,delta)
    change=(p-old)*60.
    return np.c_[x[:,0],x[:,1],x[:,2], x[:,3:],proj(x[:,:3]-p[:,:3]),proj(x[:,3:]-change[:,:3]),p[:,3],p[:,5],change[:,3],change[:,5],change[:,:3]]


def returns(s,e):
    j,x,*_=s;F,N,E=full_labels(e)
    for i,start in enumerate(F):
        end=F[i+1] if i+1<len(F) else E[-1] if len(E) else j[-1]+1
        good=bool(any(start<w<end for w in N)); y=(good,good and i+1<len(F))
        ix=np.flatnonzero((j>start)&(j<min(end,start+39))&(x[:,4]<-.85)&(x[:,1]<-.86)&(x[:,1]>-1.58))
        if len(ix):yield i,ix,y


def value_samples(full,paired):
    X=[];Y=[];grp=[];c=Counter()
    for ident,e,s in full:
        if split(ident)!='train':continue
        z=pack(s)
        for i,k,y in returns(z,e):
            q=realized(z,k[::3]);X.extend(q);Y.extend([y]*len(q));grp.extend([ident]*len(q));c['full_receipts']+=1
    for ident,g,p in paired:
        if split(ident)!='train':continue
        for w,paid,answer,s in p:
            z=pack(s);j,x,*_=z
            k=np.flatnonzero((x[:,4]<-.85)&(x[:,1]<-.86)&(x[:,1]>-1.58)&(j<j[0]+34))[::3]
            if len(k):
                X.extend(realized(z,k));Y.extend([(paid,answer)]*len(k));grp.extend([ident]*len(k));c['actual_repeat_actions']+=1
    return Value(np.array(X),np.array(Y),np.array(grp)),dict(c)


class Value:
    def __init__(self,x,y,g):
        self.raw,self.y,self.g=x,y,g
        self.center=np.mean(x,axis=0);self.scale=np.maximum(.05,x.std(0));self.x=(x-self.center)/self.scale
        _,j,m=np.unique(g,return_inverse=True,return_counts=True);self.weight=1/np.sqrt(m[j]);
    def score(self,x):
        x=(x-self.center)/self.scale
        d=cdist(x,self.x,metric='sqeuclidean')/self.x.shape[1]
        w=np.exp(-1.5*d)*self.weight
        z=w.sum(axis=1);avg=(w@self.y+.20*np.mean(self.y,axis=0))/(z[:,None]+.20)
        return avg,d.min(1)


def forecast_audit(m,vm,full,paired):
    report={};effects=[]
    for place in ('validation','held'):
        for mode in LAGS:
            E=defaultdict(list)
            for ident,e,s in full:
                if split(ident)!=place:continue
                z=pack(s);j,x,q,r,u,v=z;k=windows(z,mode)[::3]
                if not len(k):continue
                Q,V=m.body(z,k,mode);X=m.camera(x[k],j[k],mode)
                for name,err in dict(body=Q-q[k+mode],rate=V-v[k+mode],constant_body=q[k]+mode*v[k]-q[k+mode],
                                     optic=X[:,:3]-x[k+mode,:3],constant_optic=camera_baseline(x[k],mode)[:,:3]-x[k+mode,:3]).items():
                    E[name].append(np.sqrt(np.mean(err**2)))
            report[f'{place}/{mode}']={k:float(np.median(q)) for k,q in E.items()}|{'releases':len(E['body'])}
    for ident,n,branches in paired:
        if split(ident)=='train':continue
        jets=[]
        for name,paid,power,s in branches:
            z=pack(s);i,x,q,r,u,v=z;k=windows(z,5)
            if not len(k):continue
            # Paired alternatives start no later than two controls before usable encoder history.
            jets.append((name,paid,power,z,dict(zip(i[k],k))))
        if not jets:continue
        # Only physically shared starting snapshots may grade action response. Later altered bodies do not.
        a=jets[0]
        for b in jets[1:]:
            clocks=sorted(a[-1].keys()&b[-1].keys()); hit=[]
            for t in clocks:
                ia,ib=a[-1][t],b[-1][t];z1,z2=a[3],b[3];x,q,r=z1[1:4];xb,qb,rb=z2[1:4]
                # Whole history traces need not begin at the same tick, but probe state must still be paired.
                if not (np.linalg.norm(q[ia]-qb[ib])<.035 and np.linalg.norm(r[ia]-rb[ib])<.080 and
                        np.linalg.norm(x[ia,:3]-xb[ib,:3])<.005):continue
                if np.linalg.norm(z1[4][ia:ia+5]-z2[4][ib:ib+5])<.19:continue
                hit.append((t,ia,ib));break
            if not hit:continue
            t,ia,ib=hit[0];Z=[]
            for w,k in ((a,ia),(b,ib)):
                s=w[3];Q,V=m.body(s,np.array([k]),5);X=m.camera(s[1][k:k+1],np.array([t]),5)
                P=board().predict(Q)[0,:3];T=board().predict(s[2][k+5])[0,:3]
                pred,D=vm.score(task(X,Q,V));truth,dd=vm.score(realized(s,np.array([k+5])))
                Z.append((P,T,pred[0,1],truth[0,1],D[0]))
            effects.append(dict(id=ident,group=n,stage=split(ident),clock=int(t),power=[bool(a[2]),bool(b[2])],
                                actual_m=(Z[1][1]-Z[0][1]).tolist(),forecast_m=(Z[1][0]-Z[0][0]).tolist(),
                                predicted_power=[float(z[2]) for z in Z],actual_state_readout=[float(z[3]) for z in Z],
                                support=max(float(z[-1]) for z in Z)))
    for part in ('validation','held'):
        e=[z for z in effects if z['stage']==part];obs=np.array([z['actual_m'] for z in e]);pred=np.array([z['forecast_m'] for z in e]);
        good=[x for x in e if x['power'][0]!=x['power'][1]]
        report[part+'_action']={} if not len(obs) else dict(pairs=len(obs),distinct=len({x['id'] for x in e}),
             actual_lateral_nontrivial=int(np.sum(abs(obs[:,0])>.003)),lateral_sign=int(np.sum((abs(obs[:,0])>.003)&(obs[:,0]*pred[:,0]>0.))),
             displacement_rms=float(np.sqrt(np.mean((obs-pred)**2))),zero_effect_rms=float(np.sqrt(np.mean(obs**2))),
             flips=len(good),flip_distinct=len({x['id'] for x in good}),rolled_correct=sum((z['predicted_power'][1]>z['predicted_power'][0])==z['power'][1] for z in good),
             actual_state_correct=sum((z['actual_state_readout'][1]>z['actual_state_readout'][0])==z['power'][1] for z in good))
    return report,effects


def fit():
    p=seal();start=process_time();a,b=corpus();m,counts=train(a,b);r,rc=value_samples(a,b);stats,e=forecast_audit(m,r,a,b)
    np.savez_compressed(MOD,c=m.c,b=m.b,**{f'a{h}':m.a[h] for h in LAGS},x=r.raw,y=r.y,g=r.g)
    f=stats['held/5'];u=stats['held_action'];v=stats['validation_action'];total=sum(x.get('flips',0) for x in (u,v));correct=sum(x.get('rolled_correct',0) for x in (u,v))
    gate=dict(factual=f['body']<.8*f['constant_body'] and f['optic']<f['constant_optic'],
              action=sum(x.get('distinct',0) for x in (u,v))>=6 and all(x and x['displacement_rms']<x['zero_effect_rms'] for x in (u,v)),
              power=total>=6 and correct/total>=.60)
    d=dict(protocol=_hash(PLAN),model=_hash(MOD),full_tapes=len(a),paired_groups=len(b),fit=counts,value=rc,statistics=stats,
           advancement=gate,counterfactuals=e,cpu_s=process_time()-start);_write(METRICS,d);print('TT452 honest horizon',gate,stats,flush=True)
    return d


def load():
    with np.load(MOD) as f:return Motion(f['c'],f['b'],{h:f[f'a{h}'] for h in LAGS}),Value(f['x'],f['y'],f['g'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('step',choices=['seal','fit']);a=p.parse_args();(fit if a.step=='fit' else seal)()
