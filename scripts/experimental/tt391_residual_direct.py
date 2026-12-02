"""Distill paid planner corrections into a gated instantaneous direct motor field."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.linalg import solve

from . import tt302_original_stereo_replay as capture, tt340_middle_low_practice as recent
from . import tt381_joint_height_opponent as law, tt381_play as benchmark
from . import tt386_direct_rehearsal as original, tt388_direct_transfer as transfer
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt391_residual_direct')
PLAN=ROOT/'protocol.json'
POLICY=ROOT/'field.npz'
G,MP=law.G,law.G.MP
DT=1/60.
SEED=391021226
CENTERS=320
EPS=.105
VARIANTS=((.55,.018,False),(.85,.018,False),(.55,.018,True),(.85,.018,True))
ROLES=('tt381','held')


def rails():
    with closing(law.OP.arena()) as a:
        ix=a._arm_ids[1][2]
        return (a._joint_increments[ix]*(a.control_dt/a.model.opt.timestep),a._joint_low[ix].copy(),a._joint_high[ix].copy())


def wire(goal,ref,stride,lower,upper):
    return np.clip((np.clip(goal,lower,upper)-ref)/stride,-.8,.8)


def basis(x,q,ref,ready,raw_u,older_q,prev_x):
    # No future ball estimate or predicted arrival-plane input. Joint rates are backward differences.
    return np.r_[x, x-prev_x, q[:5]-ready[:5], (q[:5]-older_q[:5])/(2*DT),
                 ref[:5]-q[:5], raw_u[:5]]


class Features:
    def __init__(self,home):self.home=home;self.begin()
    def begin(self):self.q1=self.q2=self.x1=None
    def stamp(self,x,q,ref,raw_u):
        older=q if self.q2 is None else self.q2
        old=x if self.x1 is None else self.x1
        key=basis(x,q,ref,self.home,raw_u,older,old) if x is not None else None
        self.q2,self.q1=self.q1,q.copy()
        self.x1=None if x is None else np.asarray(x).copy()
        return key


class Ordinary:
    def __init__(self,raw,home):self.raw=raw;self.home=home;self.inbound=False
    def get(self,x,q):
        if x is not None and x[4]<-.9 and x[1]<-.90:self.inbound=True
        desired=self.home
        if x is not None and (x[4]<-.9 or self.inbound and x[1]<.50):
            goal,conf=self.raw.get(x,q)
            if goal is not None:desired=self.home+conf*(goal-self.home)
        return desired


def public_runs():
    p0=transfer.assign(); excluded={c['id'] for deck in (p0['decks']['held'],law.seal()['full_active']) for c in deck['assessment']}
    pins={}; result=[]
    source={name:_read(p) for name,p in capture.SOURCES.items() if name in ('tt287-live','tt291-live')}
    for item in _read(capture.PLAN)['roster']:
        k=item['source'];i=item['id']
        if k not in source:continue
        sf=capture.SOURCES[k];d=source[k];path=capture.ROOT/(capture.key(item)+'.json.gz');r=d['rows'][item['i']];q=_read(path)
        if q['search_p_max_abs_error_m']>1e-8 or q['unavailable_search_outputs']:continue
        if (i in excluded or r['shot']['id']!=i or not q['same_events_placements_score'] or
            q['actions_sha256']!=digest_json(r['actions'])):raise ValueError('Training audio-visual history overlaps or differs')
        pins[str(sf)]=_hash(sf);pins[str(path)]=_hash(path)
        result.append((i,k,r,np.asarray(d['ready']),[s[1] for s in q['public_estimate']],
                       np.asarray([s[1:7] for s in q['encoder_blade']]),None))
    for k in ('ordinary-live','mixed-live'):
        sf=recent.tape(k);d=_read(sf);pins[str(sf)]=_hash(sf)
        for r in d['rows']:
            p=Path(r['tt340_public']['path']);q=_read(p);i=r['shot']['id'];rails0=q['controls']
            if (i in excluded or _hash(p)!=r['tt340_public']['sha256'] or
                q['physical_command_sha256']!=digest_json(r['actions']) or [u[3] for u in rails0]!=r['actions']):
                raise ValueError('The direct learning labels must come from the exact distinct causal tape')
            pins[str(p)]=_hash(p)
            result.append((i,k,r,np.asarray(d['ready']),[s[1] for s in rails0],np.asarray([s[2] for s in rails0]),
                           np.asarray([s[4] for s in rails0])))
    return result,pins,excluded


def data():
    entries,pins,excluded=public_runs(); stride,lower,upper=rails(); keys=[];labels=[];extended=[]; ids=[]; paid=[]; activity=[]
    with np.load(MP.BANK) as f:raw=MP.DeepField(f,'local')
    by_source=Counter(); episodes=set()
    for index,(i,role,r,home,xs,qs,sent) in enumerate(entries):
        actions=np.asarray(r['actions']);n=len(actions);base=Ordinary(raw,home); hist=Features(home)
        if len(xs)!=n or len(qs)!=n:raise ValueError('Control, encoder and public fit clocks differ')
        refs=np.zeros((n+1,6));refs[0]=home
        for j,u in enumerate(actions):refs[j+1]=np.clip(refs[j]+stride*u,lower,upper)
        if sent is not None and not np.allclose(refs[:-1],sent,atol=5e-6,rtol=0):
            raise ValueError('Public sent-reference reconstruction changed the fitted target')
        score=np.array([q['landing'] for q in r['score']['shots'] if q['side']==1]);u_ext=actions.copy()
        # Treat clipped commands as censored rather than an exact desired pose.
        # Only a repeated same-sign saturation in the original public tape extends the label.
        repeat=(np.abs(actions[:-1])>=.7999)&(actions[:-1]*actions[1:]>0.)
        u_ext[:-1]+=repeat*.55*actions[1:]
        for j in range(n):
            x=None if xs[j] is None else np.asarray(xs[j]);q=qs[j];ref=refs[j] if sent is None else sent[j]
            raw_u=wire(base.get(x,q),ref,stride,lower,upper); visible=hist.stamp(x,q,ref,raw_u)
            if visible is None:continue
            # Legal returns label only old supervised records, never live commands.
            ar=int(np.searchsorted(score,j*DT));until=score[ar]-j*DT if ar<len(score) else 99.;since=j*DT-score[ar-1] if ar else 99.
            earned=(until<=1.5 if x[4]<0 else until<=1.35 or since<=.22)
            actual=actions[j,:5];diff=actual-raw_u[:5]; allowed=bool(earned and np.max(np.abs(diff))>EPS)
            if allowed:episodes.add((index,ar));by_source[role+'_paid_residual_rows']+=1
            keys.append(visible);labels.append(diff);extended.append(u_ext[j,:5]-raw_u[:5]);ids.append(i);paid.append(earned);activity.append(allowed)
    z=dict(X=np.array(keys),Y=np.array(labels),E=np.array(extended),groups=np.array(ids),paid=np.array(paid),active=np.array(activity))
    if len(set(ids))<24 or len(episodes)<20 or set(ids)&excluded or not all(np.all(np.isfinite(x)) for x in z.values()):
        raise ValueError('Insufficient disjoint public paid residual support')
    return z,pins,dict(streams=len(entries),releases=len(set(ids)),visible=len(keys),positive_windows=sum(activity),
                       positive_reward_intervals=len(episodes),training_role_counts=dict(by_source))


def radial(x,c,sigma):
    delta=np.maximum((x*x).sum(axis=1)[:,None]+(c*c).sum(axis=1)[None,:]-2.*x@c.T,0.)
    return np.exp(-.5*delta/(sigma**2*x.shape[1]))


def weight(a, y, w, lam):
    wa=a*w[:,None];return solve(a.T@wa+lam*w.sum()*np.eye(a.shape[1]),wa.T@y,assume_a='pos')


def build(z,rows,config):
    sigma,lam,extended=config
    X,Y=np.asarray(z['X'][rows]),z['E' if extended else 'Y'][rows]
    active=z['active'][rows];gid=z['groups'][rows]
    med=np.median(X,axis=0);spread=np.quantile(X,[.10,.90],axis=0); scale=np.maximum((spread[1]-spread[0])*.50,
                                np.r_[np.full(3,.11),np.full(3,.65),np.full(6,.035),np.full(5,.07),
                                      np.full(5,.60),np.full(5,.030),np.full(5,.16)])
    nX=np.clip((X-med)/scale,-6.,6.);rng=np.random.default_rng(SEED)
    _,group,counts=np.unique(gid,return_inverse=True,return_counts=True)
    rw=1./np.sqrt(counts[group]); chosen=[]
    for mask,m in ((active,220),(~active,CENTERS-220)):
        q=np.flatnonzero(mask); w=rw[q]; chosen.extend(rng.choice(q,min(m,len(q)),replace=False,p=w/w.sum()))
    c=nX[chosen]; raw=radial(nX,c,sigma); phi=np.c_[np.ones(len(raw)),raw]
    # A binary target learns when continued use of the original direct field was enough.
    gate=weight(phi,active.astype(float),rw,.004)
    # Regress paid corrections separately. The negative windows shape the gate, not the stroke.
    motion=weight(phi[active],Y[active],rw[active],lam)
    return dict(center=c,scale=scale,median=med,gate=gate,w=motion,sigma=sigma)


def estimate(z,key):
    x=np.clip((np.atleast_2d(key)-z['median'])/z['scale'],-6.,6.); r=radial(x,z['center'],float(z['sigma']))
    f=np.c_[np.ones(len(x)),r]; g=f@z['gate']; support=r.max(axis=1)
    # Gate is a smooth one-step activation, not a movement lookup or an analytically projected contact.
    g=np.clip((g-.18)/.57,0.,1.)*np.clip((support-.14)/.38,0.,1.)
    return g,g[:,None]*np.clip(f@z['w'],-1.65,1.65)


def assess(d,m,where):
    p,y=estimate(m,d['X'][where]); base=d['X'][where,-5:];goal=d['Y'][where]+base
    applied=np.clip(base+y,-.8,.8);s=d['active'][where]; base_error=np.mean((base-goal)**2,axis=1); er=np.mean((applied-goal)**2,axis=1)
    return dict(applied_mae=float(np.mean(np.abs(applied-goal))),strong_paid_mean_square=float(er[s].mean()),
                original_raw_strong_paid_mean_square=float(base_error[s].mean()),
                passive_delta_mean_square=float(np.mean((applied[~s]-base[~s])**2)),
                effective_gate=float(np.mean(p)),objective=float(er[s].mean()+.65*np.mean((applied[~s]-base[~s])**2)))


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if p['policy_sha256']!=_hash(POLICY) or any(_hash(Path(f))!=s for f,s in p['pins'].items()):raise ValueError('Frozen direct field provenance changed')
        return p
    ROOT.mkdir(exist_ok=True,parents=True);d,files,counts=data(); ids=sorted(set(d['groups'].tolist()),key=lambda i:digest_json(['TT391 group validation',i]));held=ids[:max(6,len(ids)//5)]
    use=np.isin(d['groups'],held);audit=[]
    for config in VARIANTS:
        m=build(d,~use,config);audit.append(dict(config=config,**assess(d,m,use)))
    chosen=min(audit,key=lambda q:q['objective']);final=build(d,np.ones(len(d['groups']),dtype=bool),chosen['config'])
    np.savez_compressed(POLICY,**final)
    pins=[Path(__file__),Path(benchmark.__file__),Path(original.__file__),MP.BANK,G.COURSE.OPTIC,capture.PLAN,recent.PLAN,
          transfer.PLAN,law.PLAN,law.ROOT/'active-plan.json',original.PLAN,original.POLICY]
    p=dict(schema='tt391-paid-conditioned-absolute-residual-direct-v1',pins={**files,**{str(f):_hash(f) for f in pins}},
           policy_sha256=_hash(POLICY),training=counts,releases=ids,archival_validation_releases=held,
           archived_validation=audit,chosen=chosen,design='Exact stock raw field is baseline output. Learn only its appreciable '
                 'departures under the physically paid teacher, with a learned input-dependent abstention gate including raw-agree '
                 'and otherwise unsuccessful histories. Choose kernel width and exact clock or saturation-aware absolute target on '
                 'disjoint old source releases only, then refit on the entire authorized old archive. No held outcome informs choice. '
                 'Evaluation both original TT381 and separate TT388 new mixed, every complete point and far fault. One forward residual '
                 'from public camera estimates, encoder difference, and own joint reference each tick. No queued trajectory, distance '
                 'ranking of actions, optimizer, teacher, nominal model, flight-specific hard-coded projection or gradient updates.')
    _write(PLAN,p);print('TT391 fit',counts,'archive choice',chosen,flush=True)
    return p


class Corrected:
    def __init__(self,path=POLICY):
        self.policy_hash=_hash(path)
        with np.load(path) as z:self.model=dict(z)

    def play(self,raw,home,stride,lower,upper):return Readout(self,raw,home,stride,lower,upper)


class Readout:
    def __init__(self,model,raw,home,stride,lower,upper):
        self.policy_hash=model.policy_hash;self.m=model.model;self.raw=raw;self.home=home
        self.stride,self.lower,self.upper=stride,lower,upper
        self.calls=Counter();self.dist=[]
    def begin(self):
        self.core=Ordinary(self.raw,self.home);self.sensor=Features(self.home);self.calls.clear();self.dist.clear()
    def command(self,x,q,ref,stride,lower,upper):
        base=wire(self.core.get(x,q),ref,stride,lower,upper); f=self.sensor.stamp(x,q,ref,base)
        if f is not None:
            g,d=estimate(self.m,f);base[:5]=np.clip(base[:5]+d[0],-.8,.8)
            self.calls['visible']+=1;self.calls['paid_residual_active']+=float(g[0])>1e-7
            self.calls['large_residual_gate']+=float(g[0])>.6
        else:self.calls['raw_unseen']+=1
        return base,None if f is None else f,0 if f is None else int(np.sign(x[4]))


def run(role):
    p=seal(); actor=Corrected();out=ROOT/(role+'-mixed.json.gz')
    if out.exists() and any(x['tt386']['policy_sha256']!=p['policy_sha256'] for x in _read(out)['rows']):
        raise ValueError('Cannot continue a different actual pupil')
    def play(*a,**kw):
        f=actor.play(a[9],np.asarray(a[6]),a[3],a[4],a[5]);return original.play(f)(*a,**kw)
    with (transfer.assignment('held') if role=='held' else nullcontext(),
          patch.object(G,'ContinuePlayer',original.Checkpoint),patch.object(MP,'play',play)):
        result=benchmark.play(law.SOURCE,out,'mixed')
    if any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in _read(out)['rows']):
        raise ValueError('A near planner ran during output deployment')
    return result


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('stage',choices=('fit',*ROLES));k=s.parse_args().stage
    seal() if k=='fit' else run(k)
