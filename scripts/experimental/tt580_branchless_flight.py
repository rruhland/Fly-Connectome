"""Learn a supported direct gain from one actually issued response and its visible flight."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch
import fcntl

import numpy as np

from . import tt579_effect_servo as motor, tt573_expanded_course as shared
from . import tt571_consolidation as C, tt562_rehearsal_course as R
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

A=C.A
ROOT=Path('artifacts/tt580_branchless_flight')
PLAN=ROOT/'protocol.json'
BANK=ROOT/'direction-support.json'
RESULT=ROOT/'first-course.json'
OLD=ROOT/'older-retention.json'
ROLES=('carried','reset','frozen','binary','tt553')
OLD_ROLES=('carried','binary')
SEED=5804391
TICKET=5801129
N=16
FUTURE=24
PROBE=.40
LOW=.55
MEAN_GAIN=(LOW+1.)*.25
BONUS=.20
NEXT=.25
DIM=13
SHRINK=1.25


def support_bank():
    orig=_read(motor.FIT)
    if not orig['final'] or orig['source_protocol']!=_hash(shared.PLAN):
        raise ValueError('All prior factual motor evidence must be settled')
    X=[];examples=[];base=[];ids=[]
    for r in orig['fit_rows']:
        z=r['options'][0]['result']
        X.append(r['x']);ids.append(r['id'])
        base.append(float(z['legal'])+(NEXT*float(z['next_legal'])
                        if z['legal'] and z['powered'] and z['next_legal'] is not None else 0.))
        values=[]
        for k in motor.PURE:
            a=r['options'][k];q=a['result']
            g=None if q is None or a['issued']['controls']<2 else motor.credit(z,q)
            values.append(g)
        examples.append(values)
    held={c['id']for c in shared.check()['permanently_held']}
    if set(ids)&held:raise ValueError('Forbidden earlier held release in direction support')
    # Independent reference for optical shaping, equal weight per actually paid release.
    groups=[]
    for r in orig['fit_rows']:
        v=np.array([a['v']for a in r['options']if a['v']is not None and a['result']and a['result']['legal']])
        if len(v):groups.append(v)
    if len(groups)<12:raise ValueError('Physical public paid reference lacks scope')
    center=np.mean([g.mean(axis=0)for g in groups],axis=0)
    S=np.mean([((p-center).T@(p-center))/len(p) for p in groups],axis=0)
    S=.9*S+.1*np.diag(np.diag(S))+.06*np.eye(3)
    tag=dict(protocol=_hash(shared.PLAN),source=_hash(motor.FIT),x=X,relative=examples,
             physically_paid_base=base,ids=ids,center=center.tolist(),covariance=S.tolist(),
             reference_groups=len(groups),purposes='Archived matched effects only choose where and in '
             'which exact motor direction stochastic feedback is supportable. They initialize no '
             'positive online motor adjustment. The fixed optical reference uses actual paid current '
             'trajectories and equal independent root weights.')
    if BANK.exists()and _read(BANK)!=tag:raise ValueError('Changed archived support')
    if not BANK.exists():_write(BANK,tag)
    return tag


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed registered online course')
    return p


def seal():
    if PLAN.exists():return check()
    C.A.check()
    q=shared.check()
    ROOT.mkdir(exist_ok=True)
    bank=support_bank()
    with patch.multiple(R,ROOT=ROOT,NEW={'course':N,'future':FUTURE},SEED=SEED):
        sets,registry=R.fresh_decks()
    ids={int(i)for d in sets.values()for i in d['fingerprints']}
    if ids&set(bank['ids']):raise ValueError('A practice cue entered future assignments')
    old=C.A.check()['retention']
    files=[Path(__file__),BANK,motor.FIT,Path(motor.__file__),shared.PLAN,C.A.PLAN,C.EXAM,
           A.skill.P.TRAIN,A.skill.MODEL,Path(A.skill.P.__file__),Path(A.roi.__file__),
           *[C.dest('retention',i,'tt553')for i in range(len(old))]]
    plan=dict(schema='tt580-branchless-optical-fault-margin-relative-gain',
              registry=registry,decks=sets,old=[r['id']for r in old],
              pins={str(f):_hash(f)for f in files},roles=list(ROLES),seeds=dict(allocation=SEED,motor=TICKET),
              motor='All entrants use literal competent TT553 initially and on unsupported receipts. '
                    'Actual signed paired prior arms are used only to propose a credible direction, '
                    'not to initialize a residual or predict a new outcome. One actual movement with '
                    'one scalar coefficient for one observed approach, recomputing signed geometry '
                    'from the immediately current camera/encoders/reference at every actual motor clock.',
              lottery='Same ticket by sealed stream, natural point and optical cue ordinal. During '
                      '40 percent of supported action windows, actual gain is zero half the time, '
                      'or an independent uniform [0.55,1] draw. The other windows exploit a positive '
                      'supported learned gain or keep TT553. Frozen and reset use same ticket schedule. '
                      'Naturally different progress can change later physical opportunities. '
                      'Exact TT553 control uses no exploration or adaptation.',
              credit='Actual point-boundary unique public own award times/terminal reason and actual '
                     'optical action windows only. Legal including an unanswered winner gets 1. '
                     'Add .25 for a real paid later receive within the same point, not service. '
                     'Only visible legit arm faults add capped .20 paid-flight optical proximity in '
                     'shaped roles. Missing optic contributes its real binary score, not an invented '
                     'flight. No native placements, contacts or counterfactual payoff enter the update.',
              estimator='Effect features are centered by known expected assignment only on actually '
                        'randomized windows, and response is centered by a pretrial fixed nearby '
                        'stock estimate from physically measured past cues. Centering neither asserts '
                        'nor inserts a physically unplayed label. Both heads learn coherent continuous '
                        'motor dose; exploit only if learned binary safety and expected score pass. '
                        'Carried retains updates, reset learns the same within a streak but restarts '
                        'before next launch, frozen never retains or applies a learned gain, binary '
                        'control learns from identical lotteries without optical shaping.',
              disposition='First 16 complete fresh chronological streaks on all five roles; whole old '
                          '12 in both exact updated terminal states, exploration/updating off. '
                          'Old unchanged TT553 physical proof reused. Keep the separate 24 and its '
                          'unknown outcomes unopened unless a learned choice causes an actual new '
                          'legal success or improved continuation on an exactly shared observable '
                          'receipt, yields net benefit versus equal stochastic controls and leaves '
                          'earlier paid openings and median protected. Record harms; no tuning.',
              fixed=dict(probe=PROBE,low=LOW,mean_gain=MEAN_GAIN,bonus=BONUS,following=NEXT,shrink=SHRINK))
    _write(PLAN,plan)
    print('TT580 sealed',_hash(PLAN), {k:[r['id']for r in d['assessment']]for k,d in sets.items()},flush=True)
    return plan


class Bank:
    def __init__(self,m):
        self.X=np.asarray(m['x']);self.ref=np.asarray(m['center'])
        self.V=np.linalg.inv(m['covariance'])
        self.G=np.array([[float('nan')if x is None else x for x in v]for v in m['relative']])
        self.base=np.asarray(m['physically_paid_base'])
        local=np.sqrt(np.mean((self.X[:,None]-self.X[None,:])**2,axis=-1))
        np.fill_diagonal(local,np.inf)
        self.radius=max(.15,float(np.quantile(local.min(1),.90))*1.8)

    def choose(self,x):
        d=np.sqrt(np.mean((self.X-x)**2,axis=1))
        if min(d)>self.radius:
            return 0,0.,0.,0
        far=max(.12,float(np.sort(d)[10])*.72)
        use=d<=2.*far
        w=np.exp(-.5*(d/far)**2)*use
        if not np.any(w):return 0,0.,0.,0
        scores=np.full(8,-np.inf)
        successes=np.zeros(8,int)
        for i in range(8):
            v=self.G[:,i];good=np.isfinite(v)
            firm=(d<=1.65*far)&good
            successes[i]=sum(firm&(v>.01))
            if successes[i]<2 or not np.any(good&use):
                continue
            effect=v[good]
            av=float(w[good]@effect/(.55+sum(w[good])))
            harm=float(w[good]@(effect<-.7)/(.55+sum(w[good])))
            if av>=-.018:
                scores[i]=av-.35*harm
        ix=int(np.argmax(scores))
        if not np.isfinite(scores[ix]):
            return 0,0.,0.,0
        return 1+ix,float(scores[ix]),float(np.average(self.base,weights=w)),int(successes[ix])

    def quality(self,v):
        if v is None:return 0.
        d=np.asarray(v)-self.ref
        return float(np.exp(-float(d@self.V@d)/6.))


def vector(x,k,support,authority):
    return np.r_[1., .49*x[:6], .29*motor.T.INTENTS[k], .6*np.tanh(2.*support), .35*authority]


class Learner:
    def __init__(self,prior=None):
        self.G=np.eye(DIM)*SHRINK if prior is None else np.array(prior['gram'])
        self.b0=np.zeros(DIM)if prior is None else np.array(prior['binary_moment'])
        self.b1=np.zeros(DIM)if prior is None else np.array(prior['public_moment'])
        self.n=0 if prior is None else prior['n']
        self.active=0 if prior is None else prior['active']
        self.refresh()

    def refresh(self):
        self.w0=np.linalg.solve(self.G,self.b0);self.w1=np.linalg.solve(self.G,self.b1)

    def step(self,b,role):
        if b['propensity'] is None or role in ('frozen','tt553'):return
        f=np.asarray(b['feature'])
        # Orthogonal centered treatment. Assignment, not post-action motion, defines the
        # randomized quantity; saturation cannot masquerade as self-selected data.
        h=(b['gain']-b['propensity'])*f
        self.G+=np.outer(h,h)
        self.b0+=h*(b['binary']-b['stock_estimate'])
        r=b['binary'] if role=='binary' else b['public']
        self.b1+=h*(r-b['stock_estimate'])
        self.n+=1
        self.active+=int(b['gain']>0.)

    def decide(self,f):
        if self.n<3 or self.active<1:return 0.,0.,0.
        raw=float(self.w1@f)
        score=float(self.w0@f)
        # A modest conservative shrinkage, not nominal action-outcome supervision.
        tax=.027*np.sqrt(float(f@np.linalg.solve(self.G,f)))
        gain=float(np.clip((raw-tax)/.22,LOW,1.)) if raw>max(.065,tax) and score>-.012 else 0.
        return gain,raw,score

    def dump(self):
        return dict(gram=self.G.tolist(),binary_moment=self.b0.tolist(),
                    public_moment=self.b1.tolist(),n=self.n,active=self.active)


class Player:
    def __init__(self,bank,learn,role,seed,j,probe=True):
        self.base=A.skill.P.Player('learned')
        self.clock=A.phase_player() if role!='tt553' else None
        self.kernel=bank;self.learn=learn;self.role=role;self.seed=seed;self.j=j;self.probe=probe
        self.old=_read(A.skill.MODEL) if role!='tt553' else None
        self.tick=0;self.windows=[];self.changed=0;self.extra_cpu=0.
        self.armed=True;self.prev=None;self.axis=0;self.gain=0.;self.P=None
        self.capture=False;self.pending=0

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.extra_cpu

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        if self.role=='tt553':return u
        now=process_time();self.clock.command(x,q,ref,stride,lo,hi)
        if x is not None and x[4]>.85:
            if not self.armed:self.capture=True
            self.armed=True;self.axis=0;self.gain=0.
        if self.capture and self.windows and x is not None and x[4]>.65:
            z=self.windows[-1]['departure']
            if -1.65<x[1]<-.70 and len(z)<3:z.append(np.asarray(x[3:6]).tolist())
            if x[1]>=-.70 or len(z)>=3:self.capture=False
        if self.armed and x is not None and x[4]<-.85 and -1.63<x[1]<-.48 and self.clock.prior.age==0:
            self.armed=False;self.capture=False
            cut=dict(x=x,q=q,ref=ref,u=u,prev=q if self.prev is None else self.prev)
            ctx=motor.cue(cut)
            axis,support,stock,neighbours=self.kernel.choose(ctx)
            gain=raw=val=0.;phi=None;assignment=None;ticket=None
            if axis:
                self.P=motor.projection(cut,self.old,(stride,lo,hi))
                direction,_,_=motor.direction(x,q,self.P,motor.T.INTENTS[axis])
                valid=A.receipts.rails.limit_signed(u[:5]+direction,ref[:5],stride[:5],lo[:5],hi[:5])
                authority=float(np.linalg.norm(valid-u[:5]))
                if authority>=.09:
                    phi=vector(ctx,axis,support,authority)
                    rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.j,len(self.windows)]))
                    a,b,c=map(float,rng.random(3));ticket=[a,b,c]
                    if self.probe and a<PROBE:
                        assignment=MEAN_GAIN;gain=0. if b<.5 else LOW+(1.-LOW)*c
                    else:
                        gain,raw,val=self.learn.decide(phi)
                else:
                    axis=0
            self.axis=axis;self.gain=gain
            self.windows.append(dict(t=self.tick,feature=None if phi is None else phi.tolist(),ctx=ctx.tolist(),
                axis=axis,gain=gain,support=support,neighbours=neighbours,stock_estimate=stock,
                propensity=assignment,ticket=ticket,predicted=raw,predicted_binary=val,
                departure=[],material=0))
        v=motor.current_law(x,q,ref,stride,lo,hi,u,self.P,self.axis,self.gain)
        changed=int(np.max(np.abs(v-u))>=.025)
        if changed:self.windows[-1]['material']+=1
        self.changed+=changed;self.prev=np.asarray(q).copy();self.tick+=1;self.extra_cpu+=process_time()-now
        return v


def settlement(times,reason,end,windows,bank):
    ends=[*times];marks=[1.]*len(ends)
    if reason=='arm_fault':ends.append(end);marks.append(0.)
    last=-1.e-6;out=[];ambiguous=0
    for i,t in enumerate(ends):
        q=[w for w in windows if last<w['t']/60.<=t+1.e-9]
        last=t
        if len(q)!=1:
            ambiguous+=int(len(q)>1)
            continue
        z=q[0]
        follow=marks[i+1]if marks[i] and i+1<len(marks)else None
        y=marks[i]+(NEXT*follow if follow is not None else 0.)
        measured=np.median(z['departure'],axis=0).tolist()if len(z['departure'])>=2 else None
        bonus=BONUS*bank.quality(measured)if not marks[i]and measured is not None else 0.
        out.append(dict(t=z['t'],feature=z['feature'],axis=z['axis'],gain=z['gain'],
            propensity=z['propensity'],stock_estimate=z['stock_estimate'],legal=bool(marks[i]),
            following=follow,measured=measured,binary=y,public=y+bonus,bonus=bonus,material=z['material']))
    return out,ambiguous


def settle(point,bank):
    # Production allowlist: no native events, placements, contact, winner contact timing or private score state.
    return settlement(point['counted_times'],point['reason'],point['terminal']['time'],point['windows'],bank)


def path(role,i,stage='course'):
    return ROOT/f'{stage}-{role}-{i:02}.json.gz'


@contextmanager
def lock(name):
    with (ROOT/f'.{name}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def play(role,core,stage):
    p=check();bank=Bank(_read(BANK));d=p['decks'][stage]
    with lock(stage+'-'+role):
        A.S.C.worker([core])
        if stage=='future':raise ValueError('Separate 24 require an explicitly qualified physical enrollment')
        prior=Learner().dump()
        salts=np.random.default_rng(TICKET).integers(1,2**30,size=N)
        for i,s in enumerate(salts):
            starting=Learner().dump()if role in ('reset','frozen','tt553')else prior
            f=path(role,i,stage);tag=_hash(PLAN)
            z=_read(f)if f.exists()else dict(role=role,index=i,protocol=tag,points=[],start=starting,
                                      current=starting,complete=False,returns=0)
            if z['start']!=starting or z['protocol']!=tag:raise ValueError('Chronological prior changed')
            if not z.get('censored'):A.S.match.verify_stream(z,d,i)
            m=Learner(z['current'])
            while not z['complete']and not z.get('censored'):
                j=len(z['points']);c,shot=A.S.match.serve(d,i,j)
                one=C.episode(c,shot,j,z['returns'],Player(bank,m,role,int(s),j))
                if one['reason']=='timeout':
                    z['points'].append(one);z['censored']=True;_write(f,z)
                    break
                lab,un=settle(one,bank)
                for label in lab:m.step(label,role)
                m.refresh()
                z['points'].append(dict(one,score_feedback=lab,ambiguous=un))
                z.update(complete=one['reason']=='arm_fault',returns=one['closing_count'],current=m.dump())
                A.S.match.verify_stream(z,d,i);_write(f,z)
            prior=z['current']
            print('TT580',stage,role,i,d['assessment'][i]['id'],z['returns'],m.n,m.active,flush=True)


def measure(z):
    w=[a for q in z['points']for a in rally_outcomes(q['events'])]
    return dict(score=z['returns']if z['complete']else None,
       lower_bound=sum(len(q['counted_times'])for q in z['points']),
       opening=w[0]['legal']if w else None,powered=sum(a['powered']for a in w),
       unbroken=max(len(q['counted_times'])for q in z['points']),
       changed=sum(q['changed']for q in z['points']),
       cpu=sum(q['point_cpu_s']for q in z['points']))


def stats(a):
    q=[z['score']for z in a if z['score']is not None]
    return dict(scores=[z['score']for z in a],total=sum(q),median=median(q)if len(q)==len(a)else None,
         completed=len(q),zeros=q.count(0),best_unbroken=max(z['unbroken']for z in a),
         powers=sum(z['powered']for z in a),opening_faults=sum(z['opening']is False for z in a),
         changed=sum(z['changed']for z in a),cpu=sum(z['cpu']for z in a))


def pairs(rows,kind,comparison):
    a=[(r['roles'][kind],r['roles'][comparison])for r in rows]
    x=[u['score']-v['score']for u,v in a if u['score']is not None and v['score']is not None]
    return dict(longer=sum(v>0 for v in x),shorter=sum(v<0 for v in x),tie=x.count(0),deltas=x,
        opening_saved=sum(u['opening']is True and v['opening']is False for u,v in a),
        opening_lost=sum(u['opening']is False and v['opening']is True for u,v in a))


def report():
    p=check();d=p['decks']['course'];bank=Bank(_read(BANK));rows=[]
    prior={r:Learner().dump()for r in ROLES}
    for i,c in enumerate(d['assessment']):
        roles={};first=None
        for r in ROLES:
            f=path(r,i);z=_read(f)
            if not z['complete']and not z.get('censored'):raise ValueError('Unsettled full streaks')
            pre=Learner().dump()if r in ('frozen','reset','tt553')else prior[r]
            if z['start']!=pre:raise ValueError('Missing actually observed prior')
            if z['complete']:A.S.match.verify_stream(z,d,i)
            w=Learner(pre);lab=[]
            for pt in z['points']:
                if pt['reason']=='timeout':continue
                labels,n=settle(pt,bank)
                if (labels,n)!=(pt['score_feedback'],pt['ambiguous']):
                    raise ValueError('Public-only readout labels differ')
                for label in labels:w.step(label,r)
                w.refresh();lab.extend(labels)
            if w.dump()!=z['current']:raise ValueError('Unexpected final online state')
            prior[r]=w.dump()
            if i==0 and r!='tt553':
                q=z['points'][0]
                current=[q[k]for k in ('actions','events','placements','windows')]
                if first is None:first=current
                elif first!=current:raise ValueError('Equal-exploration entrants did not start identically')
            roles[r]=dict(**measure(z),sha256=_hash(f),seen=len(lab),
                randomized=sum(x['propensity']is not None for x in lab),
                active_probes=sum(x['propensity']is not None and x['gain']>0. for x in lab),
                learned_active=sum(x['propensity']is None and x['gain']>0. for x in lab),
                correctly_earned_probe=sum(x['propensity']is not None and x['gain']>0. and x['legal']for x in lab),
                bonuses=sum(x['bonus']>0. for x in lab))
        rows.append(dict(index=i,id=c['id'],width=c['exposure'],roles=roles))
    totals={r:stats([q['roles'][r]for q in rows]) for r in ROLES}
    paired={r:pairs(rows,'carried',r)for r in ROLES if r!='carried'}
    _write(RESULT,dict(protocol=_hash(PLAN),rows=rows,totals=totals,paired=paired,
                       terminal={r:_hash(path(r,N-1))for r in ROLES}))
    print('TT580 first course',totals,paired,flush=True)


def old(role,core):
    p=check();old=A.check();bank=Bank(_read(BANK))
    f=path(role,N-1);z=_read(f)
    if not z['complete']:raise ValueError('Cannot call a censored model the final online endpoint')
    endpoint=_hash(f);m=Learner(z['current'])
    with lock('old-'+role):
        A.S.C.worker([core])
        for i,r in enumerate(p['old']):
            d,k,name=C.context(old,'retention',i)
            if r!=name:raise ValueError('Old retained release changed')
            dst=path(role,i,'old');tag=_hash(PLAN)
            q=_read(dst)if dst.exists()else dict(index=i,protocol=tag,role=role,endpoint=endpoint,
                                               points=[],returns=0,complete=False)
            if q['endpoint']!=endpoint or q['protocol']!=tag:raise ValueError('Changed retained checkpoint')
            if not q.get('censored'):A.S.match.verify_stream(q,d,k)
            while not q['complete']and not q.get('censored'):
                j=len(q['points']);c,shot=A.S.match.serve(d,k,j)
                one=C.episode(c,shot,j,q['returns'],Player(bank,m,role,TICKET,j,probe=False))
                q['points'].append(one)
                if one['reason']=='timeout':
                    q['censored']=True;_write(dst,q)
                    break
                q.update(complete=one['reason']=='arm_fault',returns=one['closing_count'])
                A.S.match.verify_stream(q,d,k);_write(dst,q)
            print('TT580 old',role,i,r,q['returns'],flush=True)


def report_old():
    p=check();origin=A.check();rows=[]
    endpoints={r:_hash(path(r,N-1))for r in OLD_ROLES}
    for i,w in enumerate(p['old']):
        d,k,name=C.context(origin,'retention',i);res={}
        if w!=name:raise ValueError('Changed retained allocation')
        for r in ('tt553',*OLD_ROLES):
            f=C.dest('retention',i,r)if r=='tt553'else path(r,i,'old')
            z=_read(f)
            if z['complete']:A.S.match.verify_stream(z,d,k)
            elif not z.get('censored'):raise ValueError('Unsettled old physical streak')
            if r!='tt553'and z['endpoint']!=endpoints[r]:raise ValueError('Changed retained endpoint')
            res[r]=dict(**measure(z),sha256=_hash(f))
        rows.append(dict(index=i,id=w,width=d['assessment'][k]['exposure'],roles=res))
    totals={r:stats([q['roles'][r]for q in rows])for r in ('tt553',*OLD_ROLES)}
    paired={r:pairs(rows,r,'tt553')for r in OLD_ROLES}
    _write(OLD,dict(protocol=_hash(PLAN),rows=rows,totals=totals,paired=paired,endpoints=endpoints))
    print('TT580 retention',totals,paired,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','play','report','old','report_old'))
    a.add_argument('--core',type=int,default=3)
    a.add_argument('--role',choices=ROLES,default='carried')
    q=a.parse_args()
    if q.stage=='play':play(q.role,q.core,'course')
    elif q.stage=='old':old(q.role,q.core)
    else:globals()[q.stage]()
