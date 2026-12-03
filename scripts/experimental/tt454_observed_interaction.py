"""Learn measured outward ball transitions rather than score a hypothetical joint state."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt416_optical_departure as optical
from . import tt452_short_model as move
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes,return_reward

ROOT=Path('artifacts/tt454_observed_interaction'); PLAN=ROOT/'protocol.json'; MODEL=ROOT/'interaction.npz'
LEARNED=move.ROOT
EXTRA=tuple(Path('artifacts')/p for p in (
    'tt452_short_model/practice-physical.json.gz','tt452_short_model/held-physical.json.gz',
    'tt449_advantage_field/held/entry.json.gz','tt449_advantage_field/held/learned.json.gz',
    'tt453_early_reach/earned-public-movement.json.gz',
))
DEPTH=(-.94,-1.07,-1.18)
STEPS=8


def protocol():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=h for k,h in p['pins'].items()):raise ValueError('A public source or prospective readout changed')
        return p
    ROOT.mkdir(exist_ok=True,parents=True)
    p=dict(schema='tt454-observed-ball-blade-interaction',pins={str(f):_hash(f) for f in
           (Path(__file__),Path(__file__).with_name('tt_rally_credit.py'),move.MOD,move.PLAN,*move.SOURCES,*EXTRA)},
           split='Raw release mod5==2 validation and mod5==4 audit. A physical release, its signed branches and counterpart roles '
                 'all stay on one side. TT453 physically earned trace is a separate audit, never a motivating positive in the fit.',
           detection='At each of three actually observed inward depths, forecast the next eight inward camera clocks from current stereo. '
                     'Map present and achieved/rolled joint pose, rates and face changes through optically calibrated blade geometry. '
                     'Summarize the blade-relative passing window, using geometric time of nearest plane approach from these streams, '
                     'never real impact flags or return outcome to pick that time.',
           learning='Learn reversal observation, farther-plane crossing, continuous height/lateral flight, progress and time. Occluded '
                    'outcomes are masked. Keep observed unmatched and nonturn encounters. Train a distinct classifier '
                    'from only genuinely observed departure and official own legal score. A powered answer is separate '
                    'continuation evidence, never a discount on a legal score. Do not assign labels without an actual '
                    'official far delivery or for the initial own launch. No hardwired reward target or impulse law.',
           gate='Compare with TT452 on physically signed alternate returns and use all outcomes. Require at least 12 material '
                'own legal flips on >=5 release-disjoint same-origin tests, >=2/3 correct prospective rank, '
                'and demonstrated worthwhile continuous prospective departure error reduction. Only then consider physical training. '
                'Preserve ordinary paid behavior and count already missed openings on independently assigned court receipts.')
    _write(PLAN,p);return p


def tape(z):return move.pack(z)


def games():
    full,branches=move.corpus()
    for f in EXTRA[:2]:
        raw=_read(f)
        for r in raw['rows']:
            choices=[]
            for role in ('base','learned'):
                z=r[role];full.append((r['id'],z['events'],z['public']));S=tape(z['public']); F,N,E=move.full_labels(z['events'])
                if not F:continue
                boundary=F[1] if len(F)>1 else E[-1];first=rally_outcomes(z['events'])[0]
                if first['reward'] is None:continue
                good,answer=first['legal'],first['powered']
                s=next((v[0] for v in z['public'] if F[0]<v[0]<boundary and v[1] is not None and v[1][1]<-.70 and v[1][4]<-1.),None)
                if s is not None:choices.append((role,good,answer,z['public'][max(0,s-5):min(len(S[0]),int(boundary)+1,s+67)]))
            if len(choices)==2:branches.append((r['id'],'452/open',choices))
    for f in EXTRA[2:4]:full.extend(move.full_games(_read(f),2))
    r=_read(EXTRA[-1]);e=[dict(kind='legal_return',side=s,time=t) for t,s in r['score']]
    return full,branches,(r['source'],e,r['observation'])


def optical_out(z,start,end,declared):
    j,x,*_=z;a=np.flatnonzero((j>=start)&(j<min(end,start+62)))
    xs=[(int(j[k]),x[k,:3] if np.isfinite(x[k]).all() else None) for k in a if not j[k]%2]
    raw=optical.describe(xs,start);c1,c2=raw['crossings'];turn=raw['status']=='observed_outward';absent=raw['status']=='no_confirmed_outward'
    T=raw['clock'];valid=1/60.
    # Actual closest camera plane is a continuous flight measurement, not a hand goal.
    off=None if c1 is None else np.asarray(c1[1:]);far=None if c2 is None else np.asarray(c2[1:]);
    return [float(turn) if turn or absent else np.nan,float(c2 is not None) if turn or absent else np.nan,
            np.nan if far is None else far[0],np.nan if far is None else far[1],
            np.nan if c2 is None or T is None else (c2[0]-T)*valid,
            np.nan if raw['observed_forward_m'] is None else raw['observed_forward_m'],
            np.nan if off is None or far is None else far[1]-off[1]],raw


def rolls(model,z,k,h=STEPS):
    tick,x,q,r,u,v=z
    a=q[k].copy();w=v[k].copy();Q=[a.copy()];last=u[k-1]
    for j in range(k,k+h):
        a,w=model.move(a,r[j],w,last,[(r[j],u[j])]);Q.append(a.copy());last=u[j]
    return np.asarray(Q)


def vision(m,x,j):
    clocks=np.array([0,*move.LAGS]);Y=np.concatenate((x[None,:],*[m.camera(x[None,:],[j],h) for h in move.LAGS]));
    q=np.arange(STEPS+1)
    return np.column_stack([np.interp(q,clocks,Y[:,i]) for i in range(6)])


def strike(B,Q):
    # Use calibrated plane coordinates along a causal free incoming path, with
    # no hand collision/reflect impulse. Torque and pose effects are fit from data.
    pose=move.board().predict(Q);n=pose[:,3:]*np.where(pose[:,4:5]>=0,1.,-1.)
    a=move.normal_dirs(pose);rel=B[:,:3]-pose[:,:3]; p=np.einsum('nij,nj->ni',a,rel)
    begin=p[:-1];dif=np.diff(p,axis=0)
    lam=np.clip(-begin[:,2]/np.where(np.abs(dif[:,2])>1.e-6,dif[:,2],1.e-6),0,1)
    W=begin+dif*lam[:,None]
    r2=np.sum(W[:,:2]**2,axis=-1)
    l0=np.argmin(W[:,2]**2+.17*r2);t=float(l0+lam[l0]);alpha=lam[l0]
    norm=(1-alpha)*n[l0]+alpha*n[l0+1];norm/=max(1.e-8,np.linalg.norm(norm))
    center_speed=np.diff(pose[:,:3],axis=0)*60.
    omega=np.cross(n[:-1],n[1:])*60.
    tangent=W[l0,0]*a[l0,0]+W[l0,1]*a[l0,1]
    surface_speed=center_speed[l0]+np.cross(omega[l0],tangent)
    x=(1-alpha)*B[l0]+alpha*B[l0+1]
    speed=x[3:]-surface_speed
    q=W[l0];path=abs(p[:,2]);brief=np.r_[x,W[l0],np.linalg.norm(q[:2]),np.min(path),t,norm[[0,2]],surface_speed,omega[l0],
                                         a[l0]@speed,np.min(np.linalg.norm(p[:,:2],axis=1)),B[0,4:]]
    return brief


def features(m,z,start,horizon=STEPS):
    j,x,q,r,u,v=z;B=vision(m,x[start],j[start]);A=q[start:start+horizon+1];P=rolls(m,z,start,horizon)
    return strike(B,A),strike(B,P)


def cues(z,seq):
    j,x,*_=z
    for level,d in enumerate(DEPTH):
        z0=next((int(k) for k in seq if k>=1 and k+STEPS<len(j) and -.125<x[k,1]-d<0 and x[k,4]<-1.05),None)
        if z0 is not None:yield level,z0


def series(m,z,e):
    tick,x,*_=z; f,N,E=move.full_labels(e)
    for k,(start,outcome) in enumerate(zip(f,rally_outcomes(e),strict=True)):
        end=f[k+1] if k+1<len(f) else E[-1] if E else int(tick[-1])+1
        if outcome['reward'] is None:continue
        pay,power=outcome['legal'],outcome['powered']
        ix=np.flatnonzero((tick>start)&(tick<min(end,start+43))&(x[:,4]<-1.05))
        for level,j in cues(z,ix):
            y,a=optical_out(z,int(tick[j]),end,True)
            x0,x1=features(m,z,j)
            if np.isfinite(x0).all():yield k,level,j,x0,x1,y,pay,power,a['status']


def training(full,branches,m):
    s=[];meta=Counter()
    for ident,e,raw in full:
        z=tape(raw)
        for a in series(m,z,e):
            if ident==15627:continue # reserved independently acquired benchmark
            k,level,j,x0,x1,y,paid,power,status=a
            s.append((ident,level,x0,x1,y,paid,power));meta[f'ordinary_{move.split(ident)}']+=1
    for ident,unit,alts in branches:
        # These causal branches train on effects only from training releases.
        if move.split(ident)!='train' or ident==15627:continue
        for tag,paid,power,raw in alts:
            z=tape(raw);t=z[0];x=z[1];i=np.arange(1,min(len(t)-STEPS,38))
            for level,j in cues(z,i):
                a,b=features(m,z,j);y,raw=optical_out(z,int(t[j]),int(t[-1])+1,True)
                s.append((ident,level,a,b,y,return_reward(paid,received=True),power));meta['signed_actual_train']+=1
    return s,dict(meta)


def get_model(data,outcome):
    u=[d for d in data if move.split(d[0])=='train'];g,k,a,b,y,p,w=map(np.asarray,zip(*u,strict=True));
    return Factory(a,y,g,k,p if outcome=='legal' else w)


class Departure:
    def __init__(self,actual,pay,g):
        self.a=np.nan_to_num(actual,nan=0.);self.mask=np.isfinite(actual);self.pay=np.asarray(pay,dtype=float)
        self.scale=np.array([.50,.50,.48,.32,.10,.40,.24]);self.g=g
        _,i,n=np.unique(g,return_inverse=True,return_counts=True);self.w=1/np.sqrt(n[i])
    def assess(self,q,m=None):
        q=np.atleast_2d(q);m=np.ones_like(q) if m is None else m
        both=m[:,None,:]*self.mask[None,:,:]
        d=np.sum(both*((q[:,None,:]-self.a[None,:,:])/self.scale)**2,axis=-1)/np.maximum(.8,both.sum(-1))
        d+=.68*np.mean(abs(m[:,None,:]-self.mask[None,:,:]),axis=-1)
        z=np.exp(-2.5*d)*self.w;out=z@self.pay/(z.sum(axis=1)+.10)
        return out


class Factory:
    def __init__(self,pose,y,g,k,w):
        # Encounter fit never sees pay. The independently computed output may
        # be useful even when a referee return is never earned.
        self.fx,self.y,self.g,self.k,self.w=pose,y,g,k,w
        self.body_scale=np.maximum(.035,np.std(pose,axis=0));self.center=np.mean(pose,axis=0)
        self.one=Departure(y,w,g);self.x=(pose-self.center)/self.body_scale
        _,a,b=np.unique(g,return_inverse=True,return_counts=True);self.mass=1/np.sqrt(b[a]);self.valid=np.isfinite(y)
        self.zero=np.where(self.valid,y,0.)
    def predict(self,x,phase):
        f=(np.atleast_2d(x)-self.center)/self.body_scale; q=cdist(f,self.x,'sqeuclidean')/f.shape[1]
        q=q+.12*abs(np.asarray(phase).reshape(-1,1)-self.k[None,:]);wt=np.exp(-1.55*q)*self.mass
        count=wt@self.valid; mean=(wt@self.zero)/np.maximum(.00001,count)
        prob=count/np.maximum(.00001,wt.sum(axis=1,keepdims=True));prob[:,2:5]*=mean[:,1:2]
        s=self.one.assess(mean,prob)
        # A branch with no emitted ball cannot become the highest valued action.
        return mean,np.clip(prob,0.,1.),s*mean[:,0],q.min(1)


def audit_facts(data,f,outcome):
    d={};baseline=np.nanmean(f.y,axis=0)
    for side in ('validation','held'):
        j=[v for v in data if move.split(v[0])==side];g,k,a,b,y,paid,power=map(np.asarray,zip(*j,strict=True));z={}
        w=paid if outcome=='legal' else power
        for name,d0 in (('achieved',a),('rolled',b)):
            p,P,v,near=f.predict(d0,k);metrics={}
            for n,field in enumerate(('turn','far_visible','lateral_m','height_m','exit_s','forward_m','climb_m')):
                seen=np.isfinite(y[:,n]);base=np.asarray(baseline[n]);metrics[field]=dict(n=int(sum(seen)),
                    error=float(np.sqrt(np.mean((p[seen,n]-y[seen,n])**2))),constant=float(np.sqrt(np.mean((base-y[seen,n])**2))))
            metrics[outcome+'_brier']=float(np.mean((v-w)**2));z[name]=metrics
        u,pow=np.unique(g,return_counts=True);d[side]=dict(rows=len(g),releases=len(u),physical=z)
    return d


def exact_branch(m,f,full,branches):
    all0=defaultdict(list)
    for i,e,s in full:all0[i].append({r[0]:r for r in s})
    rows=[];drop=Counter()
    for i,unit,alts in branches:
        part=move.split(i)
        if part=='train' or i==15627:continue
        name,paid,power,a=alts[0];zz={z[0]:z for z in a};A=tape(a)
        for label,win,answered,b in alts[1:]:
            B=tape(b);x2={z[0]:z for z in b};join=sorted(set(zz)&set(x2));left={int(t):k for k,t in enumerate(A[0])};right={int(t):k for k,t in enumerate(B[0])}
            k=next((t for t in join if zz[t][4]!=x2[t][4]),None)
            if k is None:drop['same_controls']+=1;continue
            if zz[k][1:4]!=x2[k][1:4] or zz[k][1] is None:drop['not_shared']+=1;continue
            # The alternatives' first actuator-different common cue is determined before any outcome.
            if zz[k][1][4]>-1.05 or not -1.37<zz[k][1][1]<-.75:drop['no_inward_cue_at_divergence']+=1;continue
            if not all(k+d in left and k+d in right for d in range(STEPS+1)):drop['missing_horizon_body']+=1;continue
            history=zz.get(k-1)
            if history is None:
                history=next((s[k-1] for s in all0[i] if k in s and k-1 in s and s[k][1:4]==zz[k][1:4]),None)
            if history is None:drop['missing_causal_prior_motion']+=1;continue
            temp=[];phase=int(np.argmin(abs(np.asarray(DEPTH)-zz[k][1][1])));forecast=vision(m,np.asarray(zz[k][1]),k)
            last=np.asarray(zz[k][2])[:5]-np.asarray(history[2])[:5]
            for s,index in ((A,left[k]),(B,right[k])):
                arr=list(s);arr[5]=arr[5].copy();arr[5][index]=last;arr[4]=arr[4].copy()
                if index>=1:arr[4][index-1]=history[4][:5];Q=rolls(m,arr,index)
                else:
                    qq=arr[2][index];w=last;Q=[qq];u0=np.asarray(history[4][:5]);
                    for q in range(STEPS):
                        uq=arr[4][index+q];r=arr[3][index+q];qq,w=m.move(qq,r,w,u0,[(r,uq)]);u0=uq;Q.append(qq)
                    Q=np.asarray(Q)
                a0=strike(forecast,arr[2][index:index+STEPS+1]);a1=strike(forecast,Q)
                sample,rd=optical_out(arr,k,int(s[0][-1])+1,True); p=f.predict(np.array([a0,a1]),np.full(2,phase)); temp.append((sample,p,rd))
            u,v=temp; measured=np.array([o[0] for o in temp]);on=np.array([o[1][0][1] for o in temp]);opt=np.array([o[1][2] for o in temp]);
            clean=lambda V:np.asarray(V,dtype=object).tolist() if np.isfinite(V).all() else [clean(w) if np.ndim(w)>0 else float(w) if np.isfinite(w) else None for w in V]
            rows.append(dict(id=i,scope=part,unit=unit,clock=k,near_x=zz[k][1][0],start_y=zz[k][1][1],role=label,
                             powered=[bool(power),bool(answered)],legal=[bool(paid),bool(win)],observed=clean(measured),rolled=clean(on),
                             score_actual=[float(v) for v in opt[:,0]],score_rolled=[float(v) for v in opt[:,1]],
                             control_l2=float(np.linalg.norm(A[4][left[k]:left[k]+STEPS]-B[4][right[k]:right[k]+STEPS]))))
    return rows,dict(drop)


def contrast(rows,outcome):
    D={};results={}
    for typ in ('validation','held','both'):
        z=[p for p in rows if typ=='both' or p['scope']==typ];Y=np.asarray([p['observed'] for p in z],dtype=float);X=np.asarray([p['rolled'] for p in z],dtype=float)
        u=[r for r in z if r[outcome][0]!=r[outcome][1]]
        P={k:sum(np.sign(r[k][1]-r[k][0])==int(r[outcome][1])-int(r[outcome][0]) for r in u) for k in ('score_rolled','score_actual')}
        measured=Y[:,1]-Y[:,0];pred=X[:,1]-X[:,0];D={}
        for j,k in enumerate(('turn','far_visible','lateral_m','height_m','exit_s','forward_m','climb_m')):
            sees=np.isfinite(measured[:,j]);a=measured[sees,j];b=pred[sees,j];material=abs(a)>.002
            D[k]=dict(n=len(a),rms=float(np.sqrt(np.mean((a-b)**2))) if len(a) else None,
                      zero=float(np.sqrt(np.mean(a*a))) if len(a) else None,sign=int(sum(a[material]*b[material]>0)),detectable=int(sum(material)))
        results[typ]=dict(n=len(z),distinct=len({r['id'] for r in z}),flips=len(u),flip_sources=len({r['id'] for r in u}),
                          rolled_correct=P['score_rolled'],actual_correct=P['score_actual'],effect=D)
    return results


def check_donated(m,F,extra):
    # The public TT453 donation did not log command reference, so grade only the
    # achieved-body interaction. Never fabricate a reference for a forecast.
    ident,e,raw=extra;tick=np.asarray([z[0] for z in raw]);q=np.asarray([z[2] for z in raw]);x=np.asarray([z[1] or [np.nan]*6 for z in raw]);ret=[]
    f,N,E=move.full_labels(e)
    for i,(t,o) in enumerate(zip(f,rally_outcomes(e),strict=True)):
        if o['reward'] is None:continue
        end=f[i+1] if i+1<len(f) else tick[-1]+1;paid,power=o['legal'],o['powered']
        ids=np.flatnonzero((tick>t)&(tick<min(end,t+43))&(x[:,4]<-1.05))
        for phase,k in cues((tick,x),ids):
            body=q[k:k+STEPS+1];B=vision(m,x[k],tick[k]);features=strike(B,body)
            v=F.predict(features,np.asarray([phase]));x0,status=optical_out((tick,x),int(tick[k]),end,True)
            ret.append(dict(source=ident,leg=i,phase=phase,paid=paid,power=power,predicted_actual=float(v[2][0]),
                            observed_visible=status['status'],rolled='missing logged public command reference'))
    return ret


def run():
    p=protocol();m,v=move.load();start=process_time();a,b,extra=games();s,account=training(a,b,m);F=get_model(s,'legal');other=get_model(s,'powered')
    facts=audit_facts(s,F,'legal');rows,drop=exact_branch(m,F,a,b);res=contrast(rows,'legal');g=res['both'];o=check_donated(m,F,extra)
    additional,_=exact_branch(m,other,a,b);secondary=contrast(additional,'powered')
    np.savez_compressed(MODEL,x=F.fx,y=F.y,g=F.g,phase=F.k,legal=F.w,power=other.w)
    detect=g['effect'];scale_ok=any(detect[k]['n']>=10 and detect[k]['zero']>0. and detect[k]['rms']<.90*detect[k]['zero'] for k in ('lateral_m','height_m','exit_s','forward_m'))
    gate=g['flips']>=12 and g['flip_sources']>=5 and g['rolled_correct']/g['flips']>=2/3 and scale_ok
    R=dict(protocol=_hash(PLAN),model=_hash(MODEL),source_full=len(a),recorded_signed_groups=len(b),samples=account,
           all_measured_pairs=rows,pair_failures=drop,factual=facts,signed=res,powered_secondary=secondary,
           tt453_separate=o,enable_physical=gate,cpu_s=process_time()-start)
    _write(ROOT/'results.json',R);print('TT454 interaction gate',gate,'signed',g,'unavailable',drop,'training',account,flush=True);return R


if __name__=='__main__':run()
