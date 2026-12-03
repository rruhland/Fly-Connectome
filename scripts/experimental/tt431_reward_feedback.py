"""Learn a local continuous joint feedback correction on real native physical payoffs."""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt419_signed_motor as source, tt405_physical_batch as batch
from . import tt416_optical_departure as optics, tt391_residual_report as pair_report
from . import tt399_central_report as grade
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt431_reward_feedback')
PLAN=ROOT/'protocol.json'; HELD=ROOT/'held-plan.json'; BEST=ROOT/'earned-model.json'
BALANCE=ROOT/'practice-summary.json'
C,G,MP,D=source.CENTER,source.G,source.MP,source.DIRECT
SEED=4311203
DEPTH=-.64
SHAPE=(8,5)
GENS=8
MEMBERS=10
HORIZON=150
A=1.10
WIDTH=np.array([.17,.17,.21,.11,.10,.10,.10,.10])[:,None]
WORKER=None


def smooth(x):
    x=np.clip(x,0.,1.); return x*x*(3.-2.*x)


def family(x):
    if x is None:return 0.
    p=np.array([abs(x[0]),abs(x[2]-.835),abs(x[3]),abs(x[4]+3.76)])
    return float(np.prod(smooth((np.array([.235,.147,1.51,.99])-p)/[.065,.062,.40,.38])))


def can_latch(x):
    return x is not None and -.83<x[1]<DEPTH and x[4]<-1.15


def candidate_cases():
    old=_read(source.ARCHIVE); pool=[]
    for i,r in enumerate(old['rows']):
        sens=r['tt386']['sensor']; delivered=r['placements']['delivered']
        for o in delivered:
            f=o['far_contact'];contact=o['near_contact']; b=o['near_bounce'];leg=o['leg']
            rows=[(t,x) for t,x,*_ in sens if f['time']<t*MP.DT<b['time']+.35 and can_latch(x)]
            if not rows:continue
            t,x=rows[0];gate=family(x)
            if not (gate>.82 and (contact is None or contact['time']>t*MP.DT+.09)):continue
            paid=bool(o['near_landed']);answer=paid and leg+1<len(delivered)
            if paid and not answer:continue  # Real unpowered pay remains in full-game exams.
            pool.append(dict(id=r['shot']['id'],index=i,leg=leg,tick=t,optical=x,
                             optical_family_weight=gate,archive_paid=paid,archive_answer=answer,
                             input_sha256=C.mixed.h.arrival(r['events'],o)))
    return pool


def pick_cases():
    rng=np.random.default_rng(SEED); options=candidate_cases();used=set();roles={}
    for k, quotas in [('train',[(True,0,3),(False,0,3),(True,1,3),(False,1,3)]),
                      ('validate',[(True,0,2),(False,0,2),(True,1,1),(False,1,1)])]:
        rows=[]
        for paid,later,n in quotas:
            possible=[o for o in options if o['archive_paid']==paid and bool(o['leg'])==bool(later)]
            if k=='train':
                # Front-load constrained *miss* source groups. Protect flexibility in later paid starts.
                possible.sort(key=lambda o:(any(x['id']==o['id'] and x['archive_paid']!=paid for x in options)
                                             if paid else False,o['id'],o['leg']))
            order=rng.permutation(len(possible))
            if paid:
                # Preserve releases with later failures for the paired deficit family.
                order=sorted(order,key=lambda i:any(x['id']==possible[i]['id'] and not x['archive_paid'] and x['leg'] for x in options))
            sel=[]
            for i in order:
                z=possible[i]
                if z['id'] not in used:used.add(z['id']);sel.append(dict(z,role=k))
                if len(sel)==n:break
            if len(sel)!=n:raise ValueError(f'Public family has insufficient independent legacy support: {k},{paid},{later}')
            rows+=sel
        roles[k]=rows
    return roles


def reserve(family_roles):
    ref=C.mixed.h.old.base.low.pool; raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    deny.update(x['id'] for rows in family_roles.values() for x in rows)
    for path in G.manifests(before=431):
        for o in G.fresh.records(_read(path)):
            i=o.get('id',o.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(o[k] for k in ('seed','reply_seed') if isinstance(o.get(k),int))
    def fp(i):return digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'})
    old={fp(i) for i in deny if i in raw}; eligible=[]
    for i in sorted(ref.eligible(raw,deny,bounds)):
        if i%16!=10 or fp(i) in old:continue
        old.add(fp(i));eligible.append(i)
    rng=np.random.default_rng(SEED+1)
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(v);return v
    candidates=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
                for j,i in enumerate(rng.permutation(eligible).tolist()[:96])]
    candidates.sort(key=lambda c:C.central_draw(c,0)[0]); card=[]
    for a in np.array_split(np.arange(len(candidates)),4):
        card+=[candidates[int(i)] for i in rng.choice(a,4,replace=False)]
    rng.shuffle(card);cards=[dict(c,index=j) for j,c in enumerate(card)]
    return dict(assessment=cards,shots={str(c['id']):ref.rotate(raw[c['id']]) for c in cards},cap=G.CAP)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Experiment source changed')
        return p
    groups=pick_cases(); deck=reserve(groups); ROOT.mkdir(exist_ok=True,parents=True);_write(HELD,deck)
    p=dict(schema='tt431-native-multigeneration-feedback',source_roles=groups,held=deck,
           optimization=dict(generations=GENS,members=MEMBERS,starts_per_member=4,step_shape=list(SHAPE),
                             warm='actual TT411 final central direct field',movement_authority=A,
                             rank='1.15 earned return + .8 powered answer with .55 protected-answer and .25 protected-legal losses '
                                  'and bounded .17 public optical progress. Public optical cue includes actual optical-depth phase, '
                                  'lateral/vertical position/velocity and observed joint state/rate. Train target only real physical scores.',
                             validation='Six release-exclusive legacy source cases held out of CEM fitness; can promote a candidate '
                                        'between blocks only if no incumbent legal/answered receive is lost, at least one new physically '
                                        'answered exact receipt, and no worse answer count. Validation selects an incumbent but is not fresh.',
                             stop='Only one physical map enters 16 new held paired entire points; no final comparison if even the '
                                  'fixed local validation has no protected, newly answered receipt. Checkpoints each generation.'),
           pins={str(z):_hash(z) for z in (Path(__file__),Path(source.__file__),source.ARCHIVE,source.BASE,HELD,
                                         Path(batch.__file__),Path(C.__file__),Path(D.__file__),C.core.ATLAS,C.PLAN,C.MODEL,
                                         source.earlier.SOURCE,G.weights(source.earlier.SOURCE),G.FEEDS,G.COURSE.OPTIC)})
    _write(PLAN,p);print('TT431 sealed',[(k,[(o['id'],o['leg'],o['archive_paid']) for o in rows]) for k,rows in groups.items()],
                         'fresh', [c['id'] for c in deck['assessment']],flush=True)
    return p


class Feedback:
    def __init__(self,w=None,receipt=None):
        self.b=source.earlier.Carried(source.BASE);self.home=self.b.home
        self.w=np.zeros(SHAPE) if w is None else np.asarray(w).reshape(SHAPE)
        self.policy_hash=receipt or self.b.policy_hash
        self.begin()

    def begin(self):
        self.b.begin();self.dist=self.b.dist;self.calls=self.b.calls
        self.active=0.; self.latched=False
        self.last=None;self.prev_q=None;self.blind=0;self.when=None;self.t=-1
        self.picks=[];self.delta=[]

    def restore(self,d):
        self.begin()
        for name in source.PHASE:setattr(self.b,name,d[name])
        self.prev_q=d['q_previous'];self.t=d['t']-1

    def command(self,x,q,ref,stride,lo,hi):
        self.t+=1
        u,key,phase=self.b.command(x,q,ref,stride,lo,hi)
        vel=np.zeros(6) if self.prev_q is None else q-self.prev_q
        self.prev_q=q.copy()
        if x is None:
            self.blind+=1
            if self.blind<=2 and self.last is not None:
                x=self.last.copy();x[:3]+=x[3:]*self.blind*MP.DT
        else:self.last=np.array(x,copy=True);self.blind=0
        if x is None:return u,key,phase
        if x[4]>.45 or (x[1]>-.49 and x[4]<-1.15):
            self.active=0.;self.latched=False
        if not self.latched and can_latch(x) and self.blind==0:
            self.active=family(x);self.latched=True;self.when=self.t
            self.picks.append(dict(tick=self.t,gate=self.active,camera=list(x)))
        if not (self.active and self.when is not None and self.t-self.when<36 and -1.75<x[1]<DEPTH and x[4]<-.85):
            return u,key,phase
        d=-x[1]
        phase=np.exp(-((d-np.array([.76,1.08,1.47]))/[.19,.20,.22])**2)
        phase/=phase.sum()
        context=np.array([.62*x[0]/.16,.60*(x[4]+3.76)/.62,.40*(x[2]-.835)/.13+.32*(x[5]-.2)/2.6,
                          .58*(q[0]-self.home[0])/.23,.50*(q[1]-self.home[1])/.38+.16*vel[1]/.08])
        f=np.r_[phase,np.clip(context,-1.4,1.4)]
        gate=self.active*float(smooth((d-.64)/.105))*float(smooth((1.755-d)/.13))*(1. if self.blind==0 else .64**self.blind)
        move=A*gate*np.tanh(f@self.w)
        if np.any(move):
            z=u.copy()
            z[:5]=np.clip(u[:5]+move,np.maximum(-.80,(lo[:5]-ref[:5])/stride[:5]),
                        np.minimum(.80,(hi[:5]-ref[:5])/stride[:5]))
            self.calls['reward_feedback']+=1;self.delta.append(float(np.max(abs(u-z))))
            return z,key,-1
        return u,key,-1 if d>.64 and phase.shape==(3,) else 0


def capture(a,res,c,row,case,base):
    cam,rig,stride,lo,hi=res
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    a.launch(row['shot'],card=c); a.partner.reset(seed=c['seed']);ref=base.home.copy()
    base.begin();q0=None;target=case['tick']
    for t,(u0,src) in enumerate(zip(row['actions'],row['tt386']['sensor'],strict=True)):
        q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        if ((x is None)!=(src[1] is None) or x is not None and not np.allclose(x,src[1],atol=1e-10,rtol=0)
            or not np.array_equal(q,src[2]) or not np.allclose(ref,src[3],atol=1e-10,rtol=0)):
            raise ValueError(f'Original acquired state mismatch {case["id"]}/{case["leg"]}/{t}')
        if t==target:
            assert can_latch(x) and family(x)>.82
            st={k:getattr(base,k) for k in source.PHASE}
            packet=dict(t=t,x=x.copy(),q=q.copy(),ref=ref.copy(),case=case,prior=dict(st,t=t,q_previous=q0))
            return batch.Snapshot(a,eye,rig,packet)
        u,_,_=base.command(x,q,ref,stride,lo,hi)
        if not np.allclose(u,u0,atol=1e-12,rtol=0.):raise ValueError('Unchanged learner did not reproduce original prefix controls')
        z=a.exchange(np.asarray(u0),MP.FAR_COMMAND);ref=np.clip(ref+np.asarray(u0)*stride,lo,hi);q0=q.copy()
        if z[2] or z[3]:break
    raise ValueError('No archived physical cut reached')


def continue_point(a,res,b,reader,w):
    cam,rig,stride,lo,hi=res;eye,p=b.restore(a,rig); case=p['case']; ref=p['ref'].copy()
    reader.w=np.asarray(w).reshape(SHAPE);reader.restore(p['prior'])
    paid=answered=done=False;balls=[];actions=[];start=len(a.events);t0=p['t']
    for t in range(t0,t0+HORIZON):
        if t==t0:q,x=p['q'],p['x']
        else:
            q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        u,_,_=reader.command(x,q,ref,stride,lo,hi);ref=np.clip(ref+u*stride,lo,hi)
        if t%2==0:balls.append((t,None if x is None else x[:3].tolist()))
        actions.append(u.tolist())
        z=a.exchange(u,MP.FAR_COMMAND)
        for e in z[-1]['events']:
            if e['kind']!='legal_return':continue
            if e['side']==1:paid=True
            if e['side']==-1 and paid:answered=True
        done=bool(z[2] or z[3])
        if done or answered:break
    taken=a.point_placements()['delivered']; leg=case['leg']
    o=next((q for q in taken if q['leg']==leg),None)
    incoming=C.mixed.h.arrival(a.events,o) if o else None
    if incoming!=case['input_sha256']:
        raise ValueError(f'Branch changed the physical incoming: {case["id"]}/{leg}')
    if paid!=bool(o['near_landed']) or answered!=(paid and any(v['leg']==leg+1 for v in taken)):
        raise ValueError('Physical legal outcome and powered far response disagree')
    h=optics.describe(balls,t0);far=h['crossings'][1]
    credit=.30*float(h['crossings'][0] is not None)+.36*float(far is not None)
    if far is not None:credit+=.22*float(smooth((far[2]-.76)/.32))+.12*float(smooth((.87-abs(far[1]))/.26))
    elif h['observed_forward_m'] is not None:credit+=.25*min(1.,h['observed_forward_m']/.8)
    return dict(arrival=incoming,paid=paid,answer=answered,terminal=done,censored=not (done or answered),
                touch=o['near_contact'],outgoing_optical=h,optical_credit=credit,
                command_sha256=digest_json(actions),control_clocks=len(actions),
                changed_clocks=len(reader.delta),max_rate_delta=max(reader.delta,default=0.),
                events=a.events[start:],actions=actions)


def init_worker(cores,counter):
    global WORKER
    with counter.get_lock(): slot=counter.value;counter.value+=1
    os.sched_setaffinity(0,{cores[slot%len(cores)]})
    p=seal();old=_read(source.ARCHIVE);a_ctx=C.speed.enabled();a_ctx.__enter__()
    b_ctx=C.enabled();b_ctx.__enter__();p_ctx=patch.object(C.core,'draw',C.central_draw);p_ctx.__enter__()
    arm_ctx=MP.centered(old['ready']);arm_ctx.__enter__();a=C.core.arena();res=MP.resources(a)
    WORKER=(old,a,res,Feedback(),{},(a_ctx,b_ctx,p_ctx,arm_ctx))
    return p


def perform(task):
    case, weights=task
    d,a,r,p,cache,_=WORKER; ident=case['id']
    if ident not in cache:cache[ident]=capture(a,r,d['cards'][case['index']],d['rows'][case['index']],case,p.b)
    start=process_time();out=continue_point(a,r,cache[ident],p,weights)
    out['cpu_s']=process_time()-start
    return out


def zero_parity(cases,actual):
    for c,x in zip(cases,actual,strict=True):
        if not x['censored'] and (bool(c['archive_paid'])!=x['paid'] or bool(c['archive_answer'])!=x['answer']):
            raise ValueError('Archived factual score disagrees with zero-motor physical branch')
        if x['changed_clocks']:raise ValueError('Zero-strength actor changed a joint')


def score(out,zero):
    if out['censored']:return -2.8
    return (1.15*(int(out['paid'])-int(zero['paid']))+.80*(int(out['answer'])-int(zero['answer']))
            +.17*(out['optical_credit']-zero['optical_credit'])
            -.55*(zero['answer'] and not out['answer'])-.25*(zero['paid'] and not out['paid']))


def verify(earlier,after):
    gain=sum(not a['answer'] and b['answer'] and not b['censored'] for a,b in zip(earlier,after,strict=True))
    loss=sum(((a['answer'] and not b['answer']) or (a['paid'] and not b['paid']) or b['censored'])
             for a,b in zip(earlier,after,strict=True))
    return dict(gain=gain,loss=loss,paid=sum(b['paid'] for b in after),answer=sum(b['answer'] for b in after),
                eligible=bool(gain and not loss))


def train(cores):
    p=seal();C_train=p['source_roles']['train']; dev=p['source_roles']['validate']
    all_cases=C_train+dev; pin=_hash(PLAN);z=np.zeros(SHAPE)
    profile=ROOT/'zero-physical.json.gz';start=perf_counter();ctx=get_context('spawn')
    with ctx.Pool(len(cores),initializer=init_worker,initargs=(tuple(cores),ctx.Value('i',0))) as P:
        def physical(cases,members):
            out=P.map(perform,[(c,np.asarray(w)) for w in members for c in cases],chunksize=1)
            return [out[j:j+len(cases)] for j in range(0,len(out),len(cases))]
        if profile.exists():baseline=_read(profile)['rows']
        else:
            baseline=physical(all_cases,[z])[0]
            zero_parity(all_cases,baseline)
            _write(profile,dict(plan=pin,rows=baseline))
        zero_parity(all_cases,baseline)
        if any(x['censored'] for x in baseline):raise ValueError('Incomplete physical controls in fixed native training family')
        train_zero={c['id']:x for c,x in zip(C_train,baseline,strict=False)}
        dev_zero=baseline[len(C_train):]; champion=z.copy();champion_data=dev_zero;best_gen=None
        mean=z.copy(); sigma=np.broadcast_to(WIDTH,SHAPE).copy()
        history=[]
        for g in range(1,GENS+1):
            f=ROOT/f'generation-{g}.json.gz'
            if f.exists():
                v=_read(f)
                if v['protocol']!=pin or not np.array_equal(v['prior_centre'],mean) or not np.array_equal(v['prior_champion'],champion):
                    raise ValueError('Carried physical CEM ancestry changed')
            else:
                rg=np.random.default_rng([SEED,g])
                ids=lambda k,side:[j for j,c in enumerate(C_train) if c['archive_paid']==k and bool(c['leg'])==side]
                inds=[int(rg.choice(ids(k,s))) for k in (False,True) for s in (False,True)]
                cohort=[C_train[j] for j in inds];ref=[train_zero[c['id']] for c in cohort]
                dirs=rg.normal(size=(4,*SHAPE))*sigma
                members=[mean]+[np.clip(mean+sign*d,-1.25,1.25) for d in dirs for sign in (1.,-1.)]+[champion]
                # Generation one's center and entrant are equal. Keep both as an independent physical parity check.
                clock=perf_counter();tr=physical(cohort,members)
                fit=[float(np.mean([score(q,b) for q,b in zip(k,ref,strict=True)])-.012*np.mean(m*m))
                     for k,m in zip(tr,members,strict=True)]
                top=list(np.argsort(fit)[::-1][:3]); elite=np.average([members[i] for i in top],axis=0,weights=[.55,.30,.15])
                new=.48*mean+.52*elite
                ss=np.sqrt(np.average([(members[i]-elite)**2 for i in top],axis=0,weights=[.55,.30,.15]))
                next_sig=np.clip(.82*sigma+.26*ss,.50*WIDTH,1.30*WIDTH)
                candidate=np.asarray(members[top[0]])
                # Physically ratify one map on a fixed family not used in any optimization batch.
                report=physical(dev,[candidate])[0]; vs_zero=verify(dev_zero,report); vs_champ=verify(champion_data,report)
                accepted=vs_zero['eligible'] and vs_champ['eligible']
                v=dict(protocol=pin,generation=g,roster=cohort,weights=np.asarray(members).tolist(),physical=tr,fitness=fit,
                       ranked_elite=top,prior_centre=mean.tolist(),prior_champion=champion.tolist(),chosen=candidate.tolist(),
                       next_centre=new.tolist(),next_sigma=next_sig.tolist(),validation=report,against_original=vs_zero,
                       against_carried=vs_champ,promoted=accepted,wall_s=perf_counter()-clock)
                _write(f,v)
            if v['promoted']:champion=np.asarray(v['chosen']);champion_data=v['validation'];best_gen=g
            mean=np.asarray(v['next_centre']);sigma=np.asarray(v['next_sigma'])
            history.append(dict(g=g,sha256=_hash(f),protected_validation=v['against_original'],
                                promoted=v['promoted'],fitness=v['fitness'],ids=[q['id'] for q in v['roster']]))
            state=dict(protocol=pin,generations=history,full_course=g==GENS,zero_sha256=_hash(profile),
                       selected_gen=best_gen,weights=champion.tolist(),validation=verify(dev_zero,champion_data),
                       application_eligible=best_gen is not None,wall_s=perf_counter()-start)
            _write(BEST,state)
            print('TT431 generation',g,'best',round(max(v['fitness']),3),'fixed transfer',v['against_original'],
                  'accepted',v['promoted'],flush=True)
        return state


def held(role):
    p=seal(); deck=p['held']; path=ROOT/f'held-{role}.json.gz'
    state=None if role=='zero' else _read(BEST)
    if state is not None and (not state['full_course'] or not state['application_eligible']):return None
    reader=Feedback(None if state is None else state['weights'],None if state is None else _hash(BEST))
    args=Namespace(n=len(deck['assessment']),mode='frozen',deck='assessment',cap=deck['cap'],feeds=G.FEEDS,resume=path.exists())
    judge=C.teacher.game
    def records(f):
        if Path(f)!=G.FEEDS:raise ValueError('Measured source changed')
        return {int(k):v for k,v in deck['shots'].items()}
    loop=D.play(reader)
    def play(*a,**kw):
        row=loop(*a,**kw);row['tt431']=dict(role=role,policy=reader.policy_hash,accepted_cues=reader.picks[:],
                                           material=len(reader.delta),max_authority=max(reader.delta,default=0.))
        return row
    with (C.speed.enabled(),patch.object(C.core,'draw',C.central_draw),patch.object(judge,'full',C.core),
          patch.object(MP,'measured_launches',records),patch.object(MP,'DeepField',lambda *a,**kw:None),
          patch.object(MP,'play',play)):
        judge.evaluate(args,source.earlier.SOURCE,HELD,path,'full',D.Checkpoint)
    d=C.mixed.h.finished(path,len(deck['assessment']))
    if d['cards']!=deck['assessment'] or any(r['tt386']['policy_sha256']!=reader.policy_hash for r in d['rows']):
        raise ValueError('Held complete points changed frozen direct policy or assignments')
    return d


def report():
    p=seal(); state=_read(BEST);out=dict(protocol=_hash(PLAN),learning_state=_hash(BEST),rollouts=state)
    if state['application_eligible']:
        d=[C.mixed.h.finished(ROOT/f'held-{k}.json.gz',len(p['held']['assessment'])) for k in ('zero','trained')]
        roles=[]
        for tape in d:
            rolls=[grade.tally(r,'central') for r in tape['rows']]
            for row in rolls:row.pop('exact_inputs')
            own=[r['return_count'][0] for r in rolls];far=[r['return_count'][1] for r in rolls]
            roles.append(dict(own=own,far=far,median=float(np.median(own)),zero=sum(not x for x in own),
                              five=sum(x>=5 for x in own),points=rolls))
        out['native_held']=roles;out['same_receipt']=pair_report.paired(*d)
    _write(ROOT/'results.json',out)
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('run',choices=('seal','train','zero','trained','report'))
    parser.add_argument('--cores',type=int,nargs='+',default=(2,4));a=parser.parse_args()
    if a.run=='train':train(a.cores)
    elif a.run=='seal':seal()
    elif a.run=='report':report()
    else:held(a.run)
