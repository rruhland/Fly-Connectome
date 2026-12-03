"""Bounded physical feasibility of a public-sensing active block on exact reached balls."""

from argparse import ArgumentParser
from contextlib import closing, contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt429_effect_feedback as b
from . import tt419_signed_motor as reference
from .tt4_transfer_trial import _hash, _read, _write

ROOT=b.ROOT
PLAN=ROOT/'feasibility-plan.json'
PULSES=ROOT/'pulse-effects.json.gz'
MODEL=ROOT/'prototype.npz'
FIT=ROOT/'prototype-fit.json'
RESULT=ROOT/'physical-feasibility.json.gz'
G,C,MP,D,batch=reference.G,reference.CENTER,reference.MP,reference.DIRECT,reference.batch
BASE=reference.BASE
ARCHIVES=(reference.ARCHIVE,reference.ROOT/'held-zero.json.gz')
NEXT_BUMP=6
PULSE=.31
RADIUS=np.array([.012,.031,.015])
ACTIVE=np.array([.80,.62])
GAINS=np.array([.73,3.15,.72])
BLEND=.82
MAX_BRANCH=135


def sources():
    docs=[_read(p) for p in ARCHIVES]
    return {r['shot']['id']:(c,r) for doc in docs for c,r in zip(doc['cards'],doc['rows'],strict=True)}


def seal():
    if PLAN.exists():
        d=_read(PLAN)
        if any(_hash(Path(p))!=v for p,v in d['pins'].items()):raise ValueError('Frozen TT429 inputs changed')
        return d
    src=sources(); cen=_read(b.CENSUS)
    usable=[x for x in cen['cases'] if x['release'] in src and x['touched']]
    chosen=[]
    def pos(v):return v['public_projected_audit_only']
    for paid in (False,True):
        for s in (-1,1):
            pool=[v for v in usable if v['leg']==0 and v['paid']==paid and s*pos(v)[0]>0]
            v=min(pool,key=lambda r:((pos(r)[0]-s*.073)/.14)**2+((pos(r)[1]-1.052)/.10)**2)
            chosen.append(v)
    ids={v['release'] for v in chosen};cal=[]
    for paid in (False,True):
        for sign in (-1,1):
            pool=[x for x in usable if x['paid']==paid and sign*pos(x)[0]>0 and x['release'] not in ids]
            pool.sort(key=lambda x:x['leg']+((pos(x)[0]-sign*.067)/.13)**2+((pos(x)[1]-1.052)/.13)**2)
            for v in pool:
                if v['release'] in ids:continue
                cal.append(v);ids.add(v['release'])
                if sum(z['paid']==paid and sign*pos(z)[0]>0 for z in cal)>=3:break
    log=dict(prototype=True,diagnostic_full_suffixes=8,calibration=cal,physical=chosen,
             active_seed=ACTIVE.tolist(),with_control_blend=BLEND,damping=GAINS.tolist(),nominal_radius=RADIUS.tolist(),
             pulses=dict(duration=b.HORIZON,two_public_phases=[0,NEXT_BUMP],amplitude=PULSE,axes=5,mirrored=True),
             pins={str(p):_hash(p) for p in (*ARCHIVES,b.CENSUS,BASE,b.board.MAP,Path(__file__),Path(b.__file__))})
    if len(cal)!=12 or len(chosen)!=4:raise ValueError('Insufficient balanced distinct real practice histories')
    _write(PLAN,log);print('TT429 enrolled 4 exact practice witnesses plus 12 disjoint pulse histories',
                           [(s['release'],s['paid'],s['public_projected_audit_only'][:2]) for s in chosen],flush=True)
    return log


@contextmanager
def physical():
    ready=_read(reference.ARCHIVE)['ready']
    with (C.speed.enabled(),C.enabled(),patch.object(C.core,'draw',C.central_draw),
          MP.centered(ready),closing(C.core.arena()) as a):
        res=MP.resources(a)
        with closing(res[0]):yield a,res


def public_at(_,row):
    s=row['tt386']['sensor']
    x=[v[1] for v in s]; q=np.asarray([v[2] for v in s]);ref=np.asarray([v[3] for v in s])
    return x,q,ref


def snapshot(a,res,c,row,times):
    with patch.object(batch,'public_at',public_at):
        return batch.prepare(a,res,c,row,dict(role='tt429',id=c['id']),[dict(tick=t) for t in times])


def pulse(a,res,ssp,row,t,j,sign):
    _,rig,stride,lo,hi=res
    ssp.restore(a,rig);q0=a.joints.copy(); ref=np.array(row['tt386']['sensor'][t][3]); commands=[];w=[]
    for jj in range(b.HORIZON):
        u=np.array(row['actions'][t+jj]);u[j]+=sign*PULSE
        u=np.clip((np.clip(ref+stride*np.clip(u,-.8,.8),lo,hi)-ref)/stride,-.8,.8)
        ref=np.clip(ref+u*stride,lo,hi); commands.append(u.tolist())
        z=a.exchange(u,MP.FAR_COMMAND);w.append(a.joints.copy())
        if z[2] or z[3] or any(e['kind']=='contact' and e.get('side')==1 for e in z[-1]['events']):
            return None
    tail_rate=(w[-1]-w[-3])/(2*b.DT)
    return dict(controls=commands, issued_mean=np.mean(commands,axis=0)[:5].tolist(),encoder=[v.tolist() for v in w],
                endpoint=np.r_[w[-1][:5]-q0[:5],b.H*tail_rate[:5]].tolist())


def calibrate():
    p=seal()
    if PULSES.exists():
        d=_read(PULSES)
        if d['protocol']!=_hash(PLAN):raise ValueError('Recorded motor pulses have incompatible assignments')
    else:d=dict(protocol=_hash(PLAN),cases=[])
    keys={z['id'] for z in d['cases']}; src=sources()
    with physical() as (a,res):
        for q in p['calibration']:
            i=q['release'];t=q['cue_clock']
            if i in keys:continue
            c,r=src[i];s=r['tt386']['sensor']
            t1=next((j for j in range(t+NEXT_BUMP,t+NEXT_BUMP+3) if s[j][1] is not None),None)
            times=[t] if t1 is None else [t,t1]
            snaps=snapshot(a,res,c,r,times); hist=[]
            for tt,sp in snaps.items():
                raw=np.asarray(s[tt][2]); prev=np.asarray(s[tt-2][2]); ref=np.asarray(s[tt][3])
                k=b.state_key(np.array(_read(ARCHIVES[0])['ready']),raw,(raw-prev)/(2*b.DT),ref)
                for j in range(5):
                    pair=[pulse(a,res,sp,r,tt,j,sign) for sign in (1,-1)]
                    hist.append(dict(tick=tt,joint=j,key=k.tolist(),pair=pair))
            d['cases'].append(dict(id=i,physical_input=q,history=hist))
            _write(PULSES,d);print('TT429 realised mirrored pulse pairs',i,sum(all(x['pair']) for x in hist),'/',len(hist),flush=True)
    return d


def geometry(exclude):
    X=[];Y=[];W=[];K=[];N=[];depth=[]; arrivals=[]
    model=b.board.BodyMap()
    cases=_read(b.CENSUS)['cases'];docs={str(f):{r['shot']['id']:r for r in _read(f)['rows']} for f in b.ARCHIVES}
    for e in cases:
        i=e['release']; k=e['leg']; j=e['cue_clock']
        if not e['paid'] or i in exclude:continue
        row=docs[e['source']][i]; s=row['tt386']['sensor']
        hit=next(v['near_contact'] for v in row['placements']['delivered'] if v['leg']==k)
        stop=min(len(s)-1,int(hit['time']/b.DT)); targets=b.blade_values(model,np.asarray(s[stop][2]))
        start=b.blade_values(model,np.asarray(s[j][2]))
        z=b.relative_key(s[j][1],s[j-1][1],start)
        K.append(np.r_[z,s[j][1][0]/.22]);N.append(targets[[3,5]]);depth.append(targets[1]);arrivals.append(i)
        supported=[t for t in range(j,stop+1) if s[t][1] is not None and s[t-1][1] is not None and s[t][1][4]<-1.]
        w=1./np.sqrt(max(1,len(supported)))
        for t in supported:
            x=s[t][1];pp=b.blade_values(model,np.asarray(s[t][2]))
            X.append(np.r_[b.relative_key(x,s[t-1][1],pp),x[0]/.22])
            Y.append(np.asarray(x)[[0,2]]-targets[[0,2]]);W.append(w)
    X,Y,W,K,N=map(np.asarray,(X,Y,W,K,N))
    ridge=lambda X,y,w,lam:np.linalg.solve(X.T@(w[:,None]*X)+lam*np.eye(X.shape[1]),X.T@(w[:,None]*y))
    return dict(registration=ridge(X,Y,W,.30), normals=ridge(K,N,np.ones(len(K)),.45),
                depth=np.array(np.median(depth)), support=K),len(X),len(set(arrivals))


def fit():
    p=seal()
    if FIT.exists():
        f=_read(FIT)
        if f['pulse_tape']!=_hash(PULSES) or f['model']!=_hash(MODEL):raise ValueError('Fitted prototype changed')
        return f
    d=_read(PULSES)
    if len(d['cases'])!=len(p['calibration']):raise ValueError('All physical pulse cases must finish before fit')
    refs=[]
    for v in d['cases']:
        for h in v['history']:
            if not all(h['pair']):continue
            u,w=h['pair']
            refs.append((h['key'],u['issued_mean'],w['issued_mean'],u['endpoint'],w['endpoint'],v['id']))
    x,up,down,yp,ym,r=map(np.asarray,zip(*refs,strict=True))
    m=b.fit_effect(x,up,down,yp,ym,r)
    rg,n,launches=geometry({z['release'] for z in p['physical']})
    err=[]
    # Same-release frames cannot both calibrate and validate the signed effect.
    val=np.unique(r)[::3];a=~np.isin(r,val)
    z=b.fit_effect(x[a],up[a],down[a],yp[a],ym[a],r[a])
    test=.5*(up[~a]-down[~a]);truth=.5*(yp[~a]-ym[~a]);estimate=test@z.act
    np.savez_compressed(MODEL,effect_drift=m.drift,effect_act=m.act,singular=m.singular,directions=m.directions,**rg)
    f=dict(pulse_tape=_hash(PULSES),model=_hash(MODEL),actual_pairs=len(refs),directions=m.directions,
           achieved_position_rms_rad=float(np.sqrt(np.mean((estimate[:,:5]-truth[:,:5])**2))),
           zero_pos_rms_rad=float(np.sqrt(np.mean(truth[:,:5]**2))),
           achieved_rate_rms=float(np.sqrt(np.mean((estimate[:,5:]-truth[:,5:])**2))/b.H),
           zero_rate_rms=float(np.sqrt(np.mean(truth[:,5:]**2))/b.H),
           prior_ball_blade_fit_frames=n,prior_genuine_training_releases=launches)
    _write(FIT,f);print('TT429 fitted real actuator and prior registered geometry',f,flush=True)
    return f


class Block:
    def __init__(self,m,active):
        self.model=m;self.body=b.board.BodyMap()
        self.base=reference.earlier.Carried(BASE)
        self.active=active;self.home=self.base.home
        self.effect=b.Effect(m['effect_drift'],m['effect_act'],m['singular'],int(m['directions']))
        self.begin()
    def begin(self):
        self.base.begin();self.last_x=None;self.q_history=[];self.steady=None;self.clock=-1;self.used=0;self.changes=[];self.loads=[]
        self.calls=self.base.calls;self.dist=self.base.dist
    def command(self,x,q,ref,stride,lo,hi):
        self.clock+=1
        P=b.blade_values(self.body,q);prior,key,phase=self.base.command(x,q,ref,stride,lo,hi)
        older=self.q_history[0] if self.q_history else q; self.q_history=(self.q_history+[q.copy()])[-2:]
        rate=(q-older)/(2*b.DT); last_x=self.last_x
        self.last_x=x
        if x is not None and (x[4]>.60 or x[1]<-1.77 or x[1]>.35):self.steady=None
        if self.steady is None and b.coherent_approach(x,last_x) and phase==-1:
            k=np.r_[b.relative_key(x,last_x,P),x[0]/.22]
            dist=np.linalg.norm(self.model['support']-k,axis=1)/np.sqrt(len(k))
            if float(dist.min())<.47:
                self.steady=(np.clip(k@self.model['normals'],[-.27,.20],[.27,.49]),self.clock)
        if self.steady is None or x is None or x[4]>-.90 or self.clock-self.steady[1]>33:return prior,key,phase
        use=x if last_x is None else last_x
        k=np.r_[b.relative_key(x,use,P),x[0]/.22]
        target=b.request(x,P,k@self.model['registration'],self.steady[0],float(self.model['depth']),
                         ACTIVE if self.active else np.zeros(2),RADIUS,GAINS)
        desired=b.decode(self.effect,b.state_key(self.home,q,rate,ref),b.blade_jacobian(self.body,q),
                         target,ref,stride,lo,hi)
        u=prior.copy();u[:5]=(1.-BLEND)*prior[:5]+BLEND*desired
        u=np.clip((np.clip(ref+stride*u,lo,hi)-ref)/stride,-.8,.8)
        self.used+=1
        self.changes.append(float(np.max(np.abs(u-prior))))
        self.loads.append(dict(clock=self.clock,normalized_signed_change=self.changes[-1],
                               actual_paddle=P.tolist(),desired_effect=target.tolist(),command=u.tolist(),body_rate=rate.tolist(),
                               public=x.tolist()))
        return u,key,phase


def branch(a,res,ssp,row,obs,spec,m,active):
    cam,rig,stride,lo,hi=res;eye,z=ssp.restore(a,rig);s=row['tt386']['sensor'];t0=z['t'];ref=z['ref'].copy()
    actor=Block(m,active)
    for t,x,q,ref0,_ in s[:t0]:
        # Restore the same public base/sensor histories, without issuing the replayed prefix twice.
        x=None if x is None else np.asarray(x);q=np.asarray(q);ref0=np.asarray(ref0)
        actor.base.command(x,q,ref0,stride,lo,hi)
        actor.last_x=x;actor.q_history=(actor.q_history+[q])[-2:];actor.clock=t
    tracks=[];n0=len(a.events);pay_seen=False; powered=False; end=None
    for t in range(t0,t0+MAX_BRANCH):
        if t==t0:q,x=z['q'],z['x']
        else:
            q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        u,_,_=actor.command(x,q,ref,stride,lo,hi)
        tracks.append([t,None if x is None else x.tolist(),q.tolist(),ref.tolist(),u.tolist(),b.blade_values(actor.body,q).tolist()])
        ref=np.clip(ref+u*stride,lo,hi);step=a.exchange(u,MP.FAR_COMMAND)
        for e in step[-1]['events']:
            if e['kind']=='legal_return' and e['side']==1:pay_seen=True
            if e['kind']=='legal_return' and e['side']==-1 and pay_seen:powered=True
            if e['kind'] in ('point','timeout','let'):end=e['kind']
        # Pilot witnesses target the exact opening. Continue to the full native terminal.
        if step[2] or step[3] or a.legal_returns+a.rival_returns-1>=G.CAP:break
    receipts=a.point_placements()['delivered']
    new=next((x for x in receipts if x['leg']==spec['leg']),None)
    if tracks[-1][0]>=t0+MAX_BRANCH-1 and end is None:
        # Retain the pilot could-not-finish, and let an ordinary reader complete the real current game below cap.
        for t in range(tracks[-1][0]+1,a.max_steps):
            q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            u,_,_=actor.command(x,q,ref,stride,lo,hi);ref=np.clip(ref+u*stride,lo,hi)
            tracks.append([t,None if x is None else x.tolist(),q.tolist(),ref.tolist(),u.tolist(),b.blade_values(actor.body,q).tolist()])
            step=a.exchange(u,MP.FAR_COMMAND)
            if step[2] or step[3] or a.legal_returns+a.rival_returns-1>=G.CAP:break
        receipts=a.point_placements()['delivered'];new=next((x for x in receipts if x['leg']==spec['leg']),None)
    near=new is not None and new['near_contact']
    found=next((e['kind'] for e in reversed(a.events) if e['kind'] in ('point','timeout','let')),None)
    body=None
    if near:
        t=int(near['time']/b.DT)
        if t0+4<=t<t0+len(tracks):
            traj=np.array([v[5] for v in tracks[t-t0-4:t-t0+1]])
            now=traj[-1];dr=(now[:3]-traj[1,:3])/(3*b.DT)
            sweep=float(np.degrees(np.max(np.arccos(np.clip(traj[:,3:]@now[3:],-1.,1.)))))
            body=dict(pose=now.tolist(),forward_up=dr[1:].tolist(),sweep_deg=sweep)
    return dict(mode='active' if active else 'hold',paid=bool(new and new['near_landed']),
                answered=bool(new and new['near_landed'] and spec['leg']+1 in {p['leg'] for p in receipts}),
                touched=bool(near),incoming_matches=reference.same(new,obs),physical_stop=found,
                duration=len(tracks), score=MP.audit(a.events,opening_side=1), target=new,
                phase_controls=actor.used,maximum_command_delta=max(actor.changes,default=0.),attained_contact_body=body,
                exit=reference.read_outgoing(tracks,new),events=a.events[n0:],trace=tracks,block=actor.loads)


def pilot():
    p=seal();f=fit()
    with np.load(MODEL) as z:m=dict(z)
    src=sources()
    d=_read(RESULT) if RESULT.exists() else dict(protocol=_hash(PLAN),prototype=f['model'],cases=[])
    if d['protocol']!=_hash(PLAN) or d['prototype']!=f['model']:raise ValueError('Changed physical witness input')
    with physical() as (a,res):
        for s in p['physical']:
            i=s['release'];t=s['cue_clock']
            if any(z['id']==i for z in d['cases']):continue
            clock=process_time();c,row=src[i];obs=next(x for x in row['placements']['delivered'] if x['leg']==s['leg'])
            aim=snapshot(a,res,c,row,[t])[t]
            arms=[branch(a,res,aim,row,obs,s,m,v) for v in (False,True)]
            d['cases'].append(dict(id=i,reference=s,incumbent_opening=obs,arms=arms,practice_cpu_s=process_time()-clock))
            _write(RESULT,d)
            print('TT429 physical witness',i,'incumbent',s['paid'],[(z['mode'],z['paid'],z['answered'],z['touched'],
                  z['incoming_matches'],z['attained_contact_body']) for z in arms],flush=True)
    return d


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','calibrate','fit','pilot','all'))
    q=p.parse_args().stage
    if q=='all':calibrate();fit();pilot()
    else:globals()[q]()
