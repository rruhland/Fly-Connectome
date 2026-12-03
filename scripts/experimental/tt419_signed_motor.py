"""Train and test bounded outgoing-stroke corrections using actual paired physical payoffs."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt395_optical_board as board, tt405_physical_batch as batch,
               tt408_central_accrual as earlier, tt411_central_course as parent)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt419_signed_motor')
PLAN=ROOT/'protocol.json'
HELD=ROOT/'held-plan.json'
ARCHIVE=parent.ROOT/'held-final.json.gz'
BASE=parent.ROOT/'practice-4-model.npz'
CAL=ROOT/'encoder-response.json'
PRACTICE=ROOT/'practice.json.gz'
FIT=ROOT/'fit.json'
CENTER=earlier.center
G,MP,DIRECT=parent.G,parent.MP,CENTER.direct
DT=CENTER.DT
SEED=419031226
N_HELD=16
PHASE=('previous','latest','stale','seen_near')
NAMES=('zero','lift+','lift-','pitch+','pitch-')
AXES=np.array([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
LIFT=.0050
PITCH=.022
MARGIN=.022
MAX_STROKE=24
MAX_BRANCH=120
H=3
SCALES=np.array([.14,.125,1.05,.75,1.4,.21,.32,.19,.82,.40])


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=d for f,d in p['pins'].items()):
            raise ValueError('TT419 source, implementation or held assignment changed')
        return p
    old=_read(ARCHIVE)
    if len(old['rows'])!=24 or any(r['tt386']['policy_sha256']!=_hash(BASE) for r in old['rows']):
        raise ValueError('Expect all genuine unassisted TT411 final source games')
    pool=G.h.old.base.low.pool if hasattr(G,'h') else CENTER.mixed.h.old.base.low.pool
    raw=pool.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=pool.reference.candidate_pool()
    deny.update(r['id'] for r in old['cards'])
    for f in G.manifests(before=419):
        for z in G.fresh.records(_read(f)):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    def fingerprint(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    banned={fingerprint(i) for i in deny if i in raw}; available=[]
    for i in sorted((i for i in pool.eligible(raw,deny,bounds) if i%16==11),key=lambda i:pool.rotate(raw[i])['pos_x']):
        v=fingerprint(i)
        if v not in banned:available.append(i); banned.add(v)
    rng=np.random.default_rng(SEED); ids=[]
    for q in np.array_split(available,4):
        ids.extend(map(int,rng.choice(q,N_HELD//4,replace=False)))
    rng.shuffle(ids)
    def seed():
        while (r:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(r);return r
    cards=[dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    deck=dict(assessment=cards,shots={str(i):pool.rotate(raw[i]) for i in ids},cap=G.CAP)
    ROOT.mkdir(parents=True,exist_ok=True); _write(HELD,deck)
    pins=(ARCHIVE,BASE,board.MAP,Path(board.__file__),Path(batch.__file__),batch.PROOF,Path(CENTER.__file__),
          Path(MP.__file__),Path(DIRECT.__file__),CENTER.core.ATLAS,earlier.SOURCE,G.weights(earlier.SOURCE),G.FEEDS,
          G.COURSE.OPTIC,CENTER.PLAN,CENTER.MODEL,HELD)
    p=dict(schema='tt419-actual-paired-signed-swings',seed=SEED,source=old['cards'],deck=deck,
           pins={str(f):_hash(f) for f in pins},options=dict(zip(NAMES,AXES.tolist(),strict=True)),
           target_each_clock=dict(up_center_m=LIFT,up_normal=PITCH,other_axes='damped hold'),
           source_policy='TT411 final search-free RGB/encoder student on all 24 archived complete central starts.',
           cue='First coherent approaching post-bounce stereo flight with y between -.72 and -1.71 m, vy < -1.2 m/s, '
           'positive blade closure and current achieved public plane lead <.35 s. No native contact, time or score in policy. '
           'Recompute smooth live closure blend and bounded motor rates each clock; small public fit gaps fade out, '
           'observed ball reversal withdraws authority until a distinct incoming flight.',
           calibration='Fit measured next-three-clock encoder displacement from public achieved q/rate, public reference lag, '
           'and actually issued signed joint controls, with per-release validation. Combine the empirical response with '
           'the archived stereo-marker-to-encoder paddle pose. No geometry queries to near simulator at evaluation.',
           training='Replay the actual pure prefix through original RGB and commands. At the already reached public cue copy '
           'plant/referee/opponent and causal reader state for training only. Verify true same receipt and physically execute '
           'signed center-up/down and pitch-up/down feedback, with all previously paid pulses retained as negative protections. '
           'Keep legal own award, actual powered next far award, optical exit and achieved public pose separately. Fit a small '
           'release-weighted local delta of paired payments plus small credit for powered answer. Optical exit paired difference '
           'breaks close choices, never outweighs an actual legal payment. No teacher, planned contact, or hidden pose.',
           held='All 16 preassigned independent original central regulation points for unmodified direct control, learned '
           'feedback, and best distinct fixed feedback if genuinely superior in physical practice. Freeze fit before held. '
           'Report typical whole-point amounts and truly identical opening inputs separately.')
    _write(PLAN,p)
    print('TT419 reserved central held IDs',ids,flush=True)
    return p


def calibrated():
    if CAL.exists():
        p=_read(CAL)
        if p['archive']!=_hash(ARCHIVE):raise ValueError('Encoder calibration source changed')
        return p
    d=_read(ARCHIVE); X=[];Y=[];Groups=[]
    for c,r in zip(d['cards'],d['rows'],strict=True):
        s=r['tt386']['sensor']; u=np.array(r['actions'])[:,:5]; q=np.array([v[2][:5] for v in s]); f=np.array([v[3][:5] for v in s])
        t=np.arange(2,len(s)-H); t=np.array([i for i in t if s[i][1] is not None and -1.75<s[i][1][1]<-.60 and s[i][1][4]<-1.0])
        # Predictor's third block is actual future commands only for identification. During play
        # only its map from a hypothetical perturbation to encoder motion is used, not a future command.
        X.extend(np.c_[(q[t]-q[t-2])/.080, (f[t]-q[t])/.100, sum(u[t+i] for i in range(H))/H, np.ones(len(t))])
        Y.extend(q[t+H]-q[t]); Groups.extend([c['id']]*len(t))
    x,y,c=np.asarray(X),np.asarray(Y),np.asarray(Groups)
    def solve(mask):
        xx,yy=x[mask],y[mask]
        return np.linalg.solve(xx.T@xx+np.diag([.35]*10+[1.50]*5+[.02]),xx.T@yy)
    splits=np.unique(c); v=np.isin(c,splits[::4]); cv=solve(~v); f=solve(np.ones(len(x),bool))
    guess=x[v]@cv; null=x[v,:10]@np.linalg.lstsq(x[~v,:10],y[~v],rcond=None)[0]
    b=f[10:15,:].T
    p=dict(schema='tt419-achieved-encoder-response', archive=_hash(ARCHIVE), rows=len(x), validation_releases=splits[::4].tolist(),
           held_rms_rad=np.std(y[v]-guess,axis=0).tolist(), lag_and_velocity_rms_rad=np.std(y[v]-null,axis=0).tolist(),
           actual_rms_rad=np.std(y[v],axis=0).tolist(), B_per_control=b.tolist(), singular_values=np.linalg.svd(b,compute_uv=False).tolist())
    _write(CAL,p)
    return p


def pose(model,q):
    b=model.predict(q)[0]
    if b[4]<0:b[3:]*=-1
    return b


def smooth(x):
    t=min(1.,max(0.,float(x)));return t*t*(3.-2.*t)


def cue(x,old_x,b,old_b):
    if x is None or x[4]>=-1.2 or not -1.78<x[1]<-.71:return None
    if x[5]<.05 and x[1]>-1.:return None
    if old_x is None or old_x[4]>=-1.2 or old_x[1]>-.60:return None
    vb=(b[:3]-old_b[:3])/(2*DT)
    dp=x[:3]-b[:3];n=b[3:];g=n@dp
    v=x[3:]-vb; cl=-n@v
    if cl<.95:return None
    age=g/cl; offs=np.linalg.norm(dp-g*n)
    if not -.045<age<.37 or offs>.61:return None
    # Optical cross/height arrival extrapolation is a cue from the received ball, not a target.
    tau=np.clip((-1.50-x[1])/min(-.95,x[4]),0.,.32)
    state=np.r_[x[0]+tau*x[3],x[2]+tau*x[5]-4.905*tau*tau,x[3:],
                b[3],b[5],dp[2]-n[2]*g,vb[2],age]/SCALES
    return float(age),float(offs),state


class Fit:
    def __init__(self,d):
        self.x=np.asarray(d['context']); self.y=np.asarray(d['paired_pay_value'])
        self.s=np.asarray(d['optical_support']); self.group=np.asarray(d['release'])
        self.fixed=int(d['fixed'])
    def choice(self,key,exclude=None):
        d=np.linalg.norm(self.x-key,axis=1); w=np.exp(-.5*(d/.93)**2)
        if exclude is not None:w[self.group==exclude]=0.
        # Correlated receipts from a long source point cannot simply outvote distinct releases.
        _,j=np.unique(self.group,return_inverse=True); mass=np.bincount(j,weights=w)
        w/=np.maximum(1.,mass[j])
        out=(w@self.y)/(w.sum()+2.6); out[0]=0.
        if w.sum()<2.:return 0,out.tolist()
        flight=w@self.s/max(1.,w.sum())
        opt=1+int(np.argmax(out[1:]+.008*flight[1:]))
        return (opt if out[opt]>MARGIN else 0),out.tolist()


class Reader:
    def __init__(self,b,option=0,fit=None,receipt=None):
        self.b=earlier.Carried(BASE); self.home=self.b.home
        self.body=board.BodyMap(); self.response=np.asarray(b); self.option=option;self.fit=fit
        self.policy_hash=receipt or self.b.policy_hash
        self.begin()
    def begin(self):
        self.b.begin(); self.calls=Counter();self.dist=self.b.dist
        self.boards=[];self.last_x=None;self.active=None;self.fade=0.;self.quiet=0
        self.t=-1;self.picks=[];self.current=None;self.changed=0;self.moves=[]
    def state(self):
        k=(*PHASE,)
        fields={name:getattr(self.b,name) for name in k}
        fields.update(boards=list(self.boards),last_x=self.last_x,active=self.active,quiet=self.quiet,fade=self.fade,t=self.t)
        return fields
    def restore(self,d):
        self.begin()
        for n,v in d.items():
            if n in PHASE:setattr(self.b,n,v)
            else:setattr(self,n,list(v) if n=='boards' else v)
    def direction(self,q,b,stride,ref,u,lo,hi,opt):
        # Differentiate only the public optical pose map, then compose with measured joint
        # response. No native contact estimate or simulated candidate runs here.
        probe=np.r_[q[None,:]+.002*np.eye(6)[:5],q[None,:]-.002*np.eye(6)[:5]]
        p=self.body.predict(probe); p[:,3:]*=np.where(p[:,4:] [:,:1]<0.,-1.,1.)
        J=((p[:5]-p[5:])/.004).T
        task=np.vstack((J[:3],.19*J[3],.19*J[5]))@self.response
        # Working against a clipped reference is not a real motor option.
        gain_lo=np.maximum(-.66,np.maximum(-.8-u[:5],(lo[:5]-ref[:5])/stride[:5]-u[:5]))
        gain_hi=np.minimum(.66,np.minimum(.8-u[:5],(hi[:5]-ref[:5])/stride[:5]-u[:5]))
        goal=np.array([0.,0.,LIFT*AXES[opt,0],0.,.19*PITCH*AXES[opt,1]])
        k=task.T@task+(.004**2)*np.eye(5)
        delta=np.clip(np.linalg.solve(k,task.T@goal),gain_lo,gain_hi)
        # Three bounded corrections for clipping's cross-axis effect, not three future commands.
        eta=1./max(1e-7,np.linalg.norm(k,ord='fro'))
        for _ in range(3):
            delta=np.clip(delta+eta*(task.T@(goal-task@delta)-(.004**2)*delta),gain_lo,gain_hi)
        return delta
    def command(self,x,q,ref,stride,lo,hi):
        self.t+=1; b=pose(self.body,q); old=self.boards[0] if self.boards else b
        current=cue(x,self.last_x,b,old)
        self.current=current
        self.boards=(self.boards+[b])[-2:]; self.last_x=x
        prior,key,phase=self.b.command(x,q,ref,stride,lo,hi)
        if x is not None and ((x[4]>.9 and x[1]>-.48) or x[1]>.30):
            self.active=None
        elif current is not None and self.active is None and .02<current[0]<.35:
            opt,value=(self.option,None) if self.option is not None else self.fit.choice(current[2])
            self.active=(opt,self.t);self.picks.append(dict(clock=self.t,option=int(opt),age=current[0],cue=current[2].tolist(),value=value))
        gate=0.
        if self.active is not None and self.active[0] and self.t-self.active[1]<MAX_STROKE:
            opt=self.active[0]
            if x is not None and (x[4]>.35 or x[1]<-1.74):
                gate=0.;self.quiet=3
            elif current is not None:
                age,offset,_=current
                gate=smooth((.36-age)/.125)*smooth((age+.037)/.060)*smooth((.60-offset)/.21)
                self.quiet=0
            elif x is None and self.quiet<2:
                self.quiet+=1;gate=.52*self.fade
            elif x is not None and x[4]<-1.2 and self.quiet<1:
                self.quiet+=1;gate=.45*self.fade
            self.fade=gate
            if gate>0:
                out=prior.copy(); out[:5]+=gate*self.direction(q,b,stride,ref,prior,lo,hi,opt)
                change=float(np.max(np.abs(out-prior)))
                self.calls['changed']+=bool(change>1e-7); self.changed+=bool(change>1e-7)
                if change>1e-7:self.moves.append([self.t,change,*b.tolist()])
                return out,key,phase
        return prior,key,phase


def read_outgoing(s,obs):
    # Use causal optical fits, not native separation velocities (native receipt only delineates training credit).
    if not obs or not obs['near_contact']:return None
    t0=obs['near_contact']['time']
    fits=[(t,v) for t,v,*_ in s if v is not None and t0+.018<t*DT<t0+.32 and -1.64<v[1]<-.33 and v[4]>.75]
    if len(fits)<3:return None
    vel=np.median([v[3:] for _,v in fits[:5]],axis=0)
    return dict(clock=fits[0][0],velocity=vel.tolist(),support=len(fits),max_height=max(v[2] for _,v in fits),
                fits=[(t,v) for t,v in fits])


def replay(a,res,c,row,actor):
    cam,rig,stride,lo,hi=res
    eye=MP.Vision(rig,a.control_dt,raw=True); eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    a.launch(row['shot'],card=c); a.partner.reset(seed=c['seed'])
    ref=actor.home.copy(); actor.begin(); env=row['placements']['delivered']; snap={}; told=set()
    for t,expected in enumerate(row['tt386']['sensor']):
        q=a.joints.copy(); x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        if (t!=expected[0] or not np.array_equal(q,expected[2]) or not np.allclose(ref,expected[3],atol=1e-10,rtol=0.)
            or (x is None)!=(expected[1] is None) or x is not None and not np.allclose(x,expected[1],atol=1e-10,rtol=0.)):
            raise ValueError(f"Wrong achieved replay at {c['id']} tick {t}")
        state=actor.state(); u,_,_=actor.command(x,q,ref,stride,lo,hi)
        if not np.allclose(u,row['actions'][t],rtol=0.,atol=1e-12):
            raise ValueError(f"Zero correction changed archived native control at {c['id']} tick {t}")
        if len(actor.picks)>len(told):
            told.add(t)
            old=next((o for o in reversed(env) if o['near_bounce']['time']<=t*DT+1e-8),None)
            if old is not None and old['leg'] not in snap and (not old['near_contact'] or old['near_contact']['time']>t*DT):
                snap[old['leg']]=batch.Snapshot(a,eye,rig,dict(t=t,q=q.copy(),x=x.copy(),ref=ref.copy(),state=state,
                                                            key=actor.picks[-1]['cue'],age=actor.picks[-1]['age']))
        end=a.exchange(u,MP.FAR_COMMAND)
        ref=np.clip(ref+u*stride,lo,hi)
        if end[2] or end[3]:break
    if digest_json(a.events)!=digest_json(row['events']):
        raise ValueError(f"Replay changed real full-game native transcript for {c['id']}")
    return snap


def continued(a,res,snapshot,actor,opt,leg):
    cam,rig,stride,lo,hi=res
    eye,p=snapshot.restore(a,rig); actor.option=opt; actor.restore(p['state']);ref=p['ref'].copy()
    native=len(a.events); logs=[]; paid=False; answered=False; endkind=None
    for t in range(p['t'],p['t']+MAX_BRANCH):
        if t==p['t']:q,x=p['q'],p['x']
        else:
            q=a.joints.copy(); x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        u,_,_=actor.command(x,q,ref,stride,lo,hi)
        logs.append([t,None if x is None else x.tolist(),q.tolist(),u.tolist(),actor.boards[-1].tolist()])
        ref=np.clip(ref+u*stride,lo,hi)
        z=a.exchange(u,MP.FAR_COMMAND)
        for e in z[-1]['events']:
            if e['kind']=='legal_return' and e.get('side')==1:paid=True
            if e['kind']=='legal_return' and e.get('side')==-1 and paid:answered=True
            if e['kind'] in ('point','let','timeout'):endkind=e['kind']
        if answered or z[2] or z[3]:break
    offer=next((o for o in a.point_placements()['delivered'] if o['leg']==leg),None)
    events=a.events[native:]
    # Record actual outgoing fitted states and actual worn stock encoder motion even on faults.
    return dict(option=NAMES[opt], paid=paid, answered=answered, end=endkind, offer=offer, events=events,
                arrival=CENTER.mixed.h.arrival(a.events,offer) if offer else None,
                changed=actor.changed, peak=max((v[1] for v in actor.moves),default=0.),
                command_sha256=digest_json([w[3] for w in logs]), optical_exit=read_outgoing(logs,offer),
                actual_motion=[(t,q,b) for t,_,q,_,b in logs[:20]], controls=len(logs), cue=actor.picks)


def same(a,b):
    if a is None or b is None:return False
    if a['near_bounce']==b['near_bounce'] and a['far_contact']==b['far_contact']:return True
    q,r=a['near_bounce'],b['near_bounce']
    return (abs(a['far_contact']['time']-b['far_contact']['time'])<1e-8 and abs(q['time']-r['time'])<1e-8 and
            all(np.allclose(q[k],r[k],atol=v,rtol=0.) for k,v in [('ball',1e-8),('velocity',1e-7),('spin',1e-6)]))


def practice():
    seal(); source=_read(ARCHIVE);cal=calibrated(); opt=Reader(cal['B_per_control']); zero=Reader(cal['B_per_control'])
    ledger=_read(PRACTICE) if PRACTICE.exists() else dict(protocol=_hash(PLAN),calibration=_hash(CAL),games=[])
    if ledger['protocol']!=_hash(PLAN) or ledger['calibration']!=_hash(CAL):raise ValueError('Wrong branch training resumption')
    if ledger['games'] and [r['id'] for r in ledger['games']]!=[c['id'] for c in source['cards'][:len(ledger['games'])]]:
        raise ValueError('Missing or duplicated assigned training source')
    with (CENTER.speed.enabled(),CENTER.enabled(),patch.object(CENTER.core,'draw',CENTER.central_draw),
          MP.centered(source['ready']),closing(CENTER.core.arena()) as a):
        res=MP.resources(a)
        with closing(res[0]):
            for i,(c,row) in enumerate(zip(source['cards'],source['rows'],strict=True)):
                if i<len(ledger['games']):continue
                t=process_time(); snaps=replay(a,res,c,row,zero); samples=[]; skipped=[]
                for o in row['placements']['delivered']:
                    leg=o['leg']; reward=bool(o['near_landed']); answer=reward and any(v['leg']==leg+1 for v in row['placements']['delivered'])
                    if leg not in snaps:skipped.append(dict(leg=leg,paid=reward));continue
                    origin=snaps[leg].packet
                    baseline=dict(option='zero',paid=reward,answered=answer,offer=o,end='factual_full_point',
                                  arrival=CENTER.mixed.h.arrival(row['events'],o),
                                  optical_exit=read_outgoing(row['tt386']['sensor'],o),changed=0)
                    variants=[baseline]+[continued(a,res,snaps[leg],opt,j,leg) for j in range(1,len(NAMES))]
                    if not ledger['games'] and not samples:
                        z=continued(a,res,snaps[leg],zero,0,leg)
                        if (not same(z['offer'],o) or z['paid']!=reward or z['answered']!=answer or
                            any(np.max(np.abs(np.array(q)-np.array(row['tt386']['sensor'][t][2])))>1e-10
                                for t,q,b in z['actual_motion'])):
                            raise ValueError('Physical clone no longer matches a separately replayed zero correction')
                        if variants[1]!=continued(a,res,snaps[leg],opt,1,leg):
                            raise ValueError('Physical clone changes a repeated perturbation')
                        baseline['zero_witness']=z
                    samples.append(dict(leg=leg,tick=origin['t'],age=origin['age'],context=origin['key'],
                                        incoming_matched=all(same(z['offer'],o) for z in variants),
                                        incoming_exact=all(z['arrival']==baseline['arrival'] for z in variants),branches=variants))
                ledger['games'].append(dict(id=c['id'],source_quota=len(row['placements']['delivered']),
                                            source_full_score=row['score'],cases=samples,no_public_cut=skipped,cpu_s=process_time()-t))
                _write(PRACTICE,ledger)
                print('TT419 practice',i+1,c['id'],'real carries',len(samples),'no cut',len(skipped),
                      'paired',[[int(z['paid']) for z in q['branches']] for q in samples],flush=True)
    return ledger


def fit():
    p=seal(); d=_read(PRACTICE)
    if d['protocol']!=_hash(PLAN) or [r['id'] for r in d['games']]!=[c['id'] for c in p['source']]:
        raise ValueError('Acquire every assigned practice source before fitting')
    if FIT.exists():
        m=_read(FIT)
        if m['practice']!=_hash(PRACTICE):raise ValueError('Different fitted practice outcomes')
        return m
    x=[];y=[];out=[];g=[];paid=[];answered=[]; optical=[]
    for game in d['games']:
        for c in game['cases']:
            if not c['incoming_matched']:continue
            b=c['branches']
            if any(not z['paid'] and z['end'] not in ('point','factual_full_point') for z in b):continue
            p=np.array([z['paid'] for z in b],int); a=np.array([z['answered'] for z in b],int)
            v=p+.13*a; e=[z['optical_exit'] for z in b]
            s=np.array([0. if e[0] is None or w is None else np.clip((w['velocity'][2]-e[0]['velocity'][2])/.8,-1.,1.)
                        for w in e])
            x.append(c['context']);y.append((v-v[0]).tolist());out.append(s.tolist());g.append(game['id'])
            paid.append(p.tolist());answered.append(a.tolist());optical.append([None if z is None else z['velocity'] for z in e])
    if not x: raise ValueError('No native paired outcomes survived exact same-receipt validation')
    P,A=np.asarray(paid),np.asarray(answered);D=np.asarray(y); rates=D.sum(axis=0)
    fixed=1+int(np.argmax(rates[1:]))
    m=dict(protocol=_hash(PLAN),practice=_hash(PRACTICE),response=_hash(CAL),context=x,paired_pay_value=y,optical_support=out,
           release=g, fixed=fixed, fixed_beats_zero=bool(rates[fixed]>0.), paid=P.sum(axis=0).tolist(),
           answered=A.sum(axis=0).tolist(),win=((P>P[:,[0]])).sum(axis=0).tolist(),loss=((P<P[:,[0]])).sum(axis=0).tolist(),
           value=rates.tolist(),visible_exit=optical)
    kernel=Fit(m); chosen=[kernel.choice(xx,exclude=i)[0] for xx,i in zip(x,g,strict=True)]
    m['leave_one_release_out']=dict(acted=int(np.count_nonzero(chosen)),pay=int(P[np.arange(len(P)),chosen].sum()),
                                    answered=int(A[np.arange(len(A)),chosen].sum()),action_counts=np.bincount(chosen,minlength=len(NAMES)).tolist())
    _write(FIT,m)
    print('TT419 fit learned',m['leave_one_release_out'],'paid',m['paid'],'wins/losses',m['win'],m['loss'],
          'fixed',NAMES[fixed],m['fixed_beats_zero'],flush=True)
    return m


def held(role):
    p=seal(); m=fit() if role!='zero' else None; cal=calibrated(); deck=p['deck']
    d=ROOT/f'held-{role}.json.gz'; opt=0 if role=='zero' else m['fixed'] if role=='fixed' else None
    reader=Reader(cal['B_per_control'],opt,None if opt is not None else Fit(m),
                  _hash(BASE) if role=='zero' else digest_json(dict(base=_hash(BASE),model=_hash(FIT),role=role)))
    if _read(HELD)!=deck:raise ValueError('Held measured roster changed')
    if d.exists() and any(r['tt386']['policy_sha256']!=reader.policy_hash for r in _read(d)['rows']):
        raise ValueError('Different controller on resume')
    judge=CENTER.teacher.game
    def records(f):
        if Path(f)!=G.FEEDS:raise ValueError('Different measured launch file')
        return {int(k):v for k,v in deck['shots'].items()}
    loop=DIRECT.play(reader)
    def play(*a,**kw):
        row=loop(*a,**kw);row['tt419']=dict(role=role,protocol=_hash(PLAN),choices=reader.picks[:],changes=reader.changed,
                                          max_abs_rate_change=max((v[1] for v in reader.moves),default=0.))
        return row
    args=Namespace(n=N_HELD,mode='frozen',deck='assessment',cap=deck['cap'],feeds=G.FEEDS,resume=d.exists())
    with (CENTER.speed.enabled(),patch.object(CENTER.core,'draw',CENTER.central_draw),patch.object(judge,'full',CENTER.core),
          patch.object(MP,'measured_launches',records),patch.object(MP,'play',play),patch.object(MP,'DeepField',lambda *a,**kw:None)):
        judge.evaluate(args,earlier.SOURCE,HELD,d,'full',DIRECT.Checkpoint)
    z=CENTER.mixed.h.finished(d,N_HELD)
    print('TT419 held',role,[(q['score']['learner'],q['score']['opponent']) for q in z['rows']],flush=True)
    return z


def complete():
    practice(); m=fit()
    for r in ('zero','learned','fixed'):held(r)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','cal','practice','fit','zero','learned','fixed','all'))
    s=parser.parse_args().stage
    {'seal':seal,'cal':lambda:print(calibrated()),'practice':practice,'fit':fit,'all':complete}.get(s,lambda:held(s))()
