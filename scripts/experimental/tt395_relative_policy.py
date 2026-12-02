"""Direct joint lessons from the sensed ball and the optically calibrated board relation."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt391_residual_direct as residual, tt392_mixed_demonstrations as mixed
from . import tt394_wide_motor_corpus as wide
from . import tt395_optical_board as optical
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash

ROOT=optical.ROOT
PLAN=ROOT/'protocol.json'
POLICY=ROOT/'relative-field.npz'
G, MP=residual.G,residual.MP
LAW, BENCHMARK=residual.law,residual.benchmark
ROLES=residual.ROLES
DT=residual.DT
LANES=slice(None,5)
ALPHA=.15
# Equalize a 25 mm face translation against ~10 degrees of rotation,
# using the known calibration-marker span rather than an interception location.
TASK_SCALE=np.array([40.,40.,40.,6.,6.,6.])


def tangent(normal):
    """Right/up axes attached to the observed face, not to any ideal contact pose."""
    forward=np.atleast_2d(normal)
    lateral=np.cross((0.,0.,1.),forward)
    upper=np.cross(forward,lateral)
    norm=np.maximum(np.linalg.norm(lateral,axis=1),.20)[:,None]
    lateral/=norm; upper/=norm
    return np.stack((lateral,upper,forward),axis=1)


def to_columns(b,v):
    return np.einsum('...ij,...j->...i',b,v)


def task_axis(axes,v):
    return np.c_[to_columns(axes,v[:,:3]),to_columns(axes,v[:,3:])]*TASK_SCALE


def code(x,q,ref,target,qold,older_body,body):
    """Causal ball-relative gap and speed plus encoder state, each in declared units."""
    axes=tangent(body[:,3:]);rates=(body-older_body)/(2*DT)
    ball_gap=to_columns(axes,x[:,:3]-body[:,:3])
    ball_rate=to_columns(axes,x[:,3:]-rates[:,:3])
    face_rate=to_columns(axes,rates[:,3:])
    key=np.c_[ball_gap,ball_rate,body[:,3:],face_rate,q[:,:5],(q[:,:5]-qold[:,:5])/(2*DT),
              ref[:,:5]-q[:,:5],target[:,:5]]
    return key,axes


def control_targets(model,axes,q,ref,u,base,stride,lo,hi):
    """An actual issued reference change represented in calibrated physical coordinates."""
    next_live=np.clip(ref+stride*u,lo,hi);next_raw=np.clip(ref+stride*base,lo,hi)
    y=task_axis(axes,model.predict(next_live)-model.predict(next_raw))
    return y


def archive():
    old,pins,excluded=residual.public_runs()
    corpus=[]
    for raw_id,role,r,home,x,q,ref in old:
        corpus.append((raw_id,role,r,home,x,q,ref))
    file=mixed.OUT; tape=_read(file); pins[str(file)]=_hash(file); pins[str(mixed.PLAN)]=_hash(mixed.PLAN)
    if len(tape['rows'])!=8 or tape['cards']!=_read(mixed.PLAN)['cards']:
        raise ValueError('Complete preassigned mixed lessons expected')
    for r in tape['rows']:
        t=r['tt392'];corpus.append((int(r['shot']['id']),'tt392-mixed',r,tape['ready'],t['x'],t['q'],t['ref']))
    wmeta=wide.ROOT/'corpus.json';w=_read(wmeta);wtape=_read(wide.SOURCE)
    pins[str(wmeta)]=_hash(wmeta);pins[str(wide.SOURCE)]=_hash(wide.SOURCE)
    if _hash(wide.SOURCE)!=w['source_sha256'] or len(w['points'])!=24:
        raise ValueError('Incomplete or altered wide-course observation')
    for r,item in zip(wtape['rows'],w['points'],strict=True):
        path=Path(item['path']);pins[str(path)]=_hash(path)
        if pins[str(path)]!=item['sha256'] or item['id']!=r['shot']['id']:
            raise ValueError('Unmatched continuous practice archive')
        with np.load(path) as packet:
            if not np.array_equal(packet['u'],r['actions']) or packet['missing'] or packet['max_search_error']>1e-8:
                raise ValueError('Wide practice archive fails original public camera parity')
            corpus.append((int(item['id']),'tt394-wide',r,wtape['ready'],packet['x'],packet['q'],packet['ref']))
    if {x[0] for x in corpus}&excluded:
        raise ValueError('Prospective full-point exam seen as teaching history')
    return corpus,pins


def data(model):
    examples,pins=archive();stride,lo,hi=residual.rails()
    arrays=[];counts=Counter();payments=set()
    with np.load(MP.BANK) as bank:raw=MP.DeepField(bank,'local')
    for i,role,r,h,xs,qs,refs in examples:
        h=np.asarray(h);n=len(r['actions']);q=np.asarray(qs);u=np.asarray(r['actions'])
        if n!=len(xs) or len(q)!=n:raise ValueError('Public sample and physical action clocks differ')
        x=np.array([np.full(6,np.nan) if v is None else v for v in xs])
        base=residual.Ordinary(raw,h)
        ref=np.broadcast_to(h,(n+1,6)).copy();fallback=[]
        for tick in range(n):
            ref[tick+1]=np.clip(ref[tick]+stride*u[tick],lo,hi)
            fallback.append(residual.wire(base.get(x[tick] if np.isfinite(x[tick]).all() else None,q[tick]),
                                          ref[tick],stride,lo,hi))
        if refs is not None and not np.allclose(ref[:-1],refs,rtol=0,atol=5e-6):
            raise ValueError('Public reference convention changed from motor issue')
        base=np.array(fallback);ref=ref[:-1]
        clock=np.arange(n);old=np.maximum(0,clock-2);lead=np.minimum(n-1,clock+3)
        body=model.predict(q)
        live=np.isfinite(x).all(axis=1)
        key,axes=code(x[live],q[live],ref[live],base[live],q[old][live],body[old][live],body[live])
        pose=control_targets(model,axes,q[live],ref[live],u[live],base[live],stride,lo,hi)
        # How this demonstrated movement actually changed the board over the next three ticks.
        # These encoder-derived targets are read from old successful releases, never online.
        rate=task_axis(axes,(body[lead][live]-body[live])/3.)
        delta=u[live,:5]-base[live,:5]
        timestamp=clock[live]*DT
        score=np.array([e['landing'] for e in r['score']['shots'] if e['side']==1])
        ar=np.searchsorted(score,timestamp)
        padded=np.r_[-99.,score,999.]
        upcoming=padded[ar+1]-timestamp;prior=timestamp-padded[ar]
        inbound=x[live,4]<-.7
        # No simulator touch clock or intercept label. Learn an ordinary motor window around
        # naturally earned landings, separating inactive and unfinished examples for the gate.
        paid=np.where(inbound,upcoming<=1.45,(upcoming<=1.30)|(prior<=.20))
        active=paid&(np.max(abs(delta),axis=1)>.105)
        counts[role+'_visible']+=int(live.sum());counts[role+'_active']+=int(active.sum())
        payments.update((role,i,int(a)) for a in ar[active])
        arrays.append(dict(X=key,P=pose,V=rate,Y=delta,groups=np.full(len(key),i),active=active,
                           ref=ref[live],q=q[live],base=base[live],actual=u[live],axes=axes))
    z={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    if not all(np.isfinite(v).all() for v in z.values()):raise ValueError('Unobserved features or teaching target')
    counts.update(streams=len(examples),releases=len(np.unique(z['groups'])),earned_intervals=len(payments),
                  visible=len(z['X']),active=int(z['active'].sum()))
    return z,pins,dict(counts)


def build(z,rows,config):
    width,reg,balance=config
    X=z['X'][rows];A=z['active'][rows];gid=z['groups'][rows]
    med=np.median(X,axis=0);lo,hi=np.quantile(X,[.10,.90],axis=0)
    scale=np.maximum((hi-lo)*.5,np.r_[.16,.16,.25, .8,.8,1.2, .23,.25,.22, .3,.3,.3,
                                     np.full(5,.28),np.full(5,.45),np.full(5,.035),np.full(5,.24)])
    nX=np.clip((X-med)/scale,-6.,6.)
    _,group,counts=np.unique(gid,return_inverse=True,return_counts=True);rw=1./np.sqrt(counts[group])
    # Reserve bases for uncommon actual approaching/striking movement, not just quiet reset observations.
    rng=np.random.default_rng(395021226); indices=[]
    for mask,n in ((A,270),(~A,108)):
        p=np.flatnonzero(mask);w=rw[p];indices.extend(rng.choice(p,n,replace=False,p=w/w.sum()))
    centers=nX[indices];mat=np.c_[np.ones(len(X)),residual.radial(nX,centers,width)]
    gate=residual.weight(mat,A.astype(float),rw,.004)
    # Weight real demonstrated moving boards, rather than treating holding still as equivalent.
    speed=np.linalg.norm(z['V'][rows],axis=1)
    w=rw*(1+balance*np.minimum(1.,speed/.55))
    labels=np.c_[z['P'][rows],z['V'][rows],z['Y'][rows]]
    test=residual.weight(mat[A],labels[A],w[A],reg)
    return dict(center=centers,median=med,scale=scale,width=width,gate=gate,output=test)


def evaluate_field(model,key):
    x=np.clip((np.atleast_2d(key)-model['median'])/model['scale'],-6.,6.)
    r=residual.radial(x,model['center'],float(model['width']));A=np.c_[np.ones(len(x)),r]
    g=np.clip((A@model['gate']-.20)/.52,0.,1.)*np.clip((r.max(1)-.15)/.35,0.,1.)
    return g,A@model['output']


def derivative(body_map,refs,base,axes,stride,lo,hi):
    """Derivative of the optical encoder map as a direct six-by-five inverse, not simulated trials."""
    next_r=np.clip(refs+base*stride,lo,hi)
    step=np.zeros((5,6));step[:,:5]=np.diag(stride[:5]*.025)
    plus=body_map.predict((next_r[:,None,:]+step).reshape(-1,6)).reshape(-1,5,6)
    minus=body_map.predict((next_r[:,None,:]-step).reshape(-1,6)).reshape(-1,5,6)
    grad=(plus-minus)/.05
    j=np.concatenate((grad[:,:,:3]@axes.transpose(0,2,1),grad[:,:,3:]@axes.transpose(0,2,1)),axis=2)
    return j*TASK_SCALE


def motor(j,g,y,base,inverse):
    # Weight the newly inferred body/face correction, anchored only against unobservable
    # joint-null motion in the demonstration. One small algebraic contraction, no optimizer.
    if not inverse:return np.clip(base+g[:,None]*y[:,12:],-.8,.8)
    z=y[:,:6]
    impulse=j@z[:,:,None]
    unconstrained=np.linalg.solve(j@j.transpose(0,2,1)+ALPHA*np.eye(5),
                                  impulse+ALPHA*y[:,12:,None])[:,:,0]
    return np.clip(base+g[:,None]*np.clip(unconstrained,-1.65,1.65),-.8,.8)


VARIANTS=((.65,.013,1.),(.90,.013,1.),(.90,.027,2.))
ARM='relative'


def assess(z,model,use,j,inverse=True):
    g,y=evaluate_field(model,z['X'][use])
    applied=motor(j,g,y,z['base'][use,:5],inverse)
    active=z['active'][use]
    diff=applied-z['actual'][use,:5]
    metric=(j.transpose(0,2,1)@(applied-z['base'][use,:5])[:,:,None])[:,:,0]-z['P'][use]
    motion=np.linalg.norm(z['V'][use],axis=1)
    priority=.6+np.minimum(motion,.65)
    wire_err=(diff**2).mean(1);task_err=(metric**2).mean(1)
    risky=((applied-z['base'][use,:5])**2).mean(1)[~active].mean()
    return dict(command_mse=float(wire_err[active].mean()),body_motion_mse=float(task_err[active].mean()),
                future_achieved_rate_mse=float(np.mean((y[active,6:12]-z['V'][use][active])**2)), quiet_mse=float(risky),
                objective=float(np.average(wire_err[active]+.50*task_err[active],weights=priority[active])+.85*risky),
                gate_mean=float(g.mean()))


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if _hash(POLICY)!=p['policy_sha256'] or any(_hash(Path(x))!=h for x,h in p['pins'].items()):
            raise ValueError('Pinned optical/body lesson changed')
        return p
    z,pins,counts=data(optical.BodyMap())
    ids=sorted(set(z['groups'].tolist()),key=lambda i:digest_json(['TT395 grouped old validation',i]))
    val=ids[:max(8,len(ids)//5)];use=np.isin(z['groups'],val)
    stride,lo,hi=residual.rails(); j=derivative(optical.BodyMap(),z['ref'][use],z['base'][use],z['axes'][use],stride,lo,hi)
    train=[];final=None
    for config in VARIANTS:
        model=build(z,~use,config)
        train.append(dict(config=config,**assess(z,model,use,j)))
    best=min(train,key=lambda a:a['objective'])
    final=build(z,np.ones(len(z['X']),dtype=bool),best['config'])
    np.savez_compressed(POLICY,**final)
    files=[Path(__file__),Path(optical.__file__),optical.MAP,optical.ROOT/'body-map.json',MP.BANK,
           LAW.PLAN,LAW.ROOT/'active-plan.json',residual.transfer.PLAN,Path(residual.original.__file__), G.COURSE.OPTIC]
    p=dict(schema='tt395-optical-body-ball-direct-physical-reference-v1',
           pins={**pins,**{str(f):_hash(f) for f in files}},policy_sha256=_hash(POLICY),training=counts,
           training_releases=ids,archival_validation_releases=val,archival_validation=train,chosen=best,
           procedure='Offline fit learns from original public signed motor output and actual legal rewards across distinct releases. '
                     'Direct target uses mapped issued-reference change in the observed board frame, with a separate target of actual '
                     'next-three-tick achieved optical-mapped encoder motion for evaluation and weighting. Analytic damped inverse '
                     'decreases shape loss while keeping its joint-null correction. Online consumes current ball, measured encoders, '
                     'two earlier encoders, and own reference. Passive old direct field is default. No marker, future packet, '
                     'true paddle/ball/clock, simulated rollout, interception plane, teacher, replay queue or backprop runs online. '
                     'Physical held comparison frozen on both TT381 and TT388 full-point rosters; no selected point or tuning.')
    _write(PLAN,p);print('TT395 fit',counts,'chosen',best,flush=True);return p


class Relative:
    """One newly observed board/ball relation and one direct regularized joint update."""
    def __init__(self,raw,home,path=POLICY):
        self.policy_hash=_hash(path)
        with np.load(path) as z:self.model=dict(z)
        self.raw=raw;self.home=home;self.body=optical.BodyMap();self.calls=Counter();self.dist=[]
    def begin(self):
        self.core=residual.Ordinary(self.raw,self.home);self.q1=self.q2=self.b1=self.b2=None
        self.calls.clear();self.dist.clear()
    def command(self,x,q,ref,stride,lower,upper):
        base=residual.wire(self.core.get(x,q),ref,stride,lower,upper)
        body=self.body.predict(q)[0]; f=None; sig=0
        if x is not None:
            qo=q if self.q2 is None else self.q2; bo=body if self.b2 is None else self.b2
            f,axes=code(np.array([x]),np.array([q]),np.array([ref]),np.array([base]),np.array([qo]),
                        np.array([bo]),np.array([body]))
            g,y=evaluate_field(self.model,f)
            self.calls['visible']+=1;self.calls['physical_residual_active']+=float(g[0])>1e-7
            self.calls['strong_physical_residual']+=float(g[0])>.6
            if g[0]>1e-7:
                j=derivative(self.body,np.array([ref]),np.array([base]),axes,stride,lower,upper)
                base[:5]=motor(j,g,y,np.atleast_2d(base[:5]),True)[0]
            f=f[0];sig=int(np.sign(x[4]))
        else:self.calls['raw_unseen']+=1
        self.q2,self.q1=self.q1,q.copy();self.b2,self.b1=self.b1,body
        return base,f,sig


def run(role):
    p=seal();out=ROOT/(role+'-mixed.json.gz')
    if out.exists() and any(v['tt386']['policy_sha256']!=p['policy_sha256'] for v in _read(out)['rows']):
        raise ValueError('Cannot append different direct behavior into existing games')
    def play(*a,**kw):
        actor=Relative(a[9],np.asarray(a[6]));return residual.original.play(actor)(*a,**kw)
    with (residual.transfer.assignment('held') if role=='held' else nullcontext(),
          patch.object(G,'ContinuePlayer',residual.original.Checkpoint),patch.object(MP,'play',play)):
        result=BENCHMARK.play(LAW.SOURCE,out,'mixed')
    if any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in _read(out)['rows']):
        raise ValueError('Near-side candidate evaluation contaminated direct deployment')
    return result


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('fit',*ROLES))
    k=ap.parse_args().stage
    seal() if k=='fit' else run(k)
