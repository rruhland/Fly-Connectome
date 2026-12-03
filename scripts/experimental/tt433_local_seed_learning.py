"""Learn a local per-receive G6 gate from actual state-matched physical practice."""
from argparse import ArgumentParser,Namespace
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt432_multireturn_feedback as t, tt433_seed_isolation as isolated
from . import tt432_seed_skill_cues as features, tt405_physical_batch as batch
from . import tt399_central_report as grading, tt391_residual_report as pairing
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=isolated.ROOT; PLAN=ROOT/'protocol.json'; FIT=ROOT/'gate.json'
PRACTICE=ROOT/'comparative-practice.json.gz'
C,G,MP,D=t.C,t.G,t.MP,t.D
SEED=4331203
N={'practice':32,'neighbor':12,'normal':16}
SEED_MAP=t.ROOT/'development-seed-g6.json'
ANCHOR=3866
K=2.55
H=1.0
WORLD=None


def key(x,q,ref,prior):
    q=np.asarray(q);x=np.asarray(x);ref=np.asarray(ref)
    dq=np.zeros(6) if prior is None else q-np.asarray(prior)
    return np.r_[(x-np.array([0.,-.67,.835,0.,-3.76,.20]))/features.OPT,
                 np.array([q[0]/.26,(q[4]+.72)/.42,(q[2]+1.44)/.65,
                           .60*dq[0]/.051,.60*dq[4]/.052,.32*(ref[0]-q[0])/.15])]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(v))!=h for v,h in p['pins'].items()):raise ValueError('Immutable physical experiment changed')
        return p
    prior=_read(t.ROOT/'seed-skill-cues.json')['comparisons'][str(ANCHOR)]['measured']
    anchor=key(prior['camera'],prior['q'],prior['ref'],np.asarray(prior['q'])-prior['dq'])
    reference=next(d for d in _read(t.ROOT/'starting-controls.json.gz')['rows'] if d['id']==ANCHOR)['plan_requests'][0]['target']
    ref=C.mixed.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    for f in G.manifests(before=433):
        for r in G.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def fp(i):return digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'})
    shapes={fp(i) for i in deny if i in raw};allow=[]
    for i in sorted(ref.eligible(raw,deny,bounds)):
        if i%16!=10 or fp(i) in shapes:continue
        shapes.add(fp(i));allow.append(i)
    rng=np.random.default_rng(SEED)
    def randseed():
        while (v:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(v);return v
    choices=rng.permutation(allow).tolist()
    def make(i,j):
        return dict(ref.card(i,'full',j,randseed()),opening='random',profile='reach',reply_seed=randseed())
    mixed=[make(i,j) for j,i in enumerate(choices[:240])]
    metric=lambda c:np.linalg.norm((np.asarray(C.central_draw(c,0))-reference)/[.18,.13,.11,.52])
    close=sorted(mixed,key=metric)[:72]
    selected=dict(practice=[],neighbor=[],normal=[])
    for sub in np.array_split(np.arange(len(close)),4):
        order=rng.permutation(sub)
        selected['practice']+=[close[i] for i in order[:8]]
        selected['neighbor']+=[close[i] for i in order[8:11]]
    normal=[make(i,j) for j,i in enumerate(choices[240:336])]
    normal.sort(key=lambda q:C.central_draw(q,0)[0])
    for sub in np.array_split(np.arange(len(normal)),4):
        selected['normal']+=[normal[i] for i in rng.choice(sub,4,replace=False)]
    decks={}
    for role,seq in selected.items():
        rng.shuffle(seq);cards=[dict(c,index=j) for j,c in enumerate(seq)]
        if len(cards)!=N[role]:raise ValueError('Insufficient unique measurement roster')
        decks[role]=dict(assessment=cards,shots={str(c['id']):ref.rotate(raw[c['id']]) for c in cards},cap=G.CAP)
        _write(ROOT/f'{role}-plan.json',decks[role])
    p=dict(schema='tt433-local-reception-experience-g6',decks=decks,seed=SEED,anchor_public=anchor.tolist(),
           trained_candidate='G6 only, a separate physical learned map from the actual TT432 whole-point search',
           enrollment='Enroll 32 wholly new measured starts before outcomes. Choose only from genuinely continuous central-law '
                      'requested openings, ranking proximity to one archived request, not received flight or actual outcome. '
                      'Keep all scout misses or lack of a playable programmed far offer. Store one first opening and one later '
                      'visually proximal fork at most per original reached point, only from the independently measured public scalar '
                      'cue and native availability. Native information verifies receipts for training, never acts.',
           comparison='From the identical causal early visual/body state, compare original control with using full G6 only for '
                      'this physical receive, returning to original after the first true powered far response. Preserve actual own '
                      'pay and powered far reply separately. Follow to a total of up to three real local own scores with reply, '
                      'or native ending. No next-ball reset.',
           fit='No advancement unless new originally failed receipts in at least two different releases now pay and receive a '
               'powered answer plus at least three separate original paid protections. Fit one continuous kernel gate from '
               'paired signed real outcome advantages, with conservative support and no release IDs at test. '
               'Use current public cue at every successive live receipt; avoid global replacement where unsupported.',
           validation='Compare original, global G6 and the learned local gate on all 12 independently requested neighboring '
                      'complete physical points per role. Move only the frozen gate to the 16 disjoint naturally varied central '
                      'points if real proximity and protected performance reproduce.')
    p['pins']={str(f):_hash(f) for f in [Path(__file__),Path(t.__file__),t.PLAN,t.ROOT/'seed-skill-cues.json',SEED_MAP,
                                          isolated.PLAN,isolated.ROOT/'isolation-results.json',old_path(),
                                          G.FEEDS,C.MODEL,C.core.ATLAS,G.COURSE.OPTIC]}
    _write(PLAN,p)
    print('TT433 sealed',{k:[r['id'] for r in v['assessment']] for k,v in decks.items()},flush=True)
    return p


def old_path():return t.old.source.BASE


def init(cores,counter):
    global WORLD
    t.world_init(cores,counter)
    WORLD=t.WORLD
    return seal()


def physical_state(actor):
    names=t.old.source.PHASE
    return {k:getattr(actor.b,k) for k in names}


def next_flags(z,track):
    for e in z[-1]['events']:
        if e['kind']=='legal_return':
            if e['side']==1 and not track[0]:track[0]=1
            elif e['side']==1:track[1]+=1
            else:track[2]+=1
        elif e['kind']=='point':track[3]=True


def scout(a,res,actor,card,shot,anchor):
    cam,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    ref=actor.home.copy();actor.begin();actor.w=np.zeros(t.SHAPE);tr=[0,0,0,False]
    collected={};all_=[];opens=[];poses=Counter();term=''
    for u in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,u,cam.capture() if u%2==0 else None,q)
        before=physical_state(actor);past=actor.prev_q; n=len(actor.picks)
        c,_,_=actor.command(x,q,ref,stride,lo,hi)
        if len(actor.picks)!=n:
            k=key(x,q,ref,past);d=float(np.linalg.norm(k-anchor));j=tr[1]
            side='opening' if j==0 else 'later'
            eligible=bool(d<K and actor.active>.60)
            e=dict(leg=j,tick=u,family=actor.active,dist=d,public_key=k.tolist(),selected=False)
            if side not in collected and eligible:
                e['selected']=True
                p=dict(t=u,x=x.copy(),q=q.copy(),ref=ref.copy(),start_near=j,start_far=tr[2],serve=tr[0],
                       prior=dict(before,t=u,q_previous=past),key=k.tolist(),distance=d,expected_first=u)
                collected[side]=batch.Snapshot(a,eye,rig,p)
            all_.append(e)
        z=a.exchange(c,MP.FAR_COMMAND);ref=np.clip(ref+c*stride,lo,hi);next_flags(z,tr)
        if tr[3]:term='point';break
        if tr[1]>=5 and tr[2]>=6:term='five_and_powered';break
        if z[2] or z[3]:break
    placements=a.point_placements(); official=MP.audit(a.events,opening_side=1)
    if official['learner']!=tr[1] or official['opponent']!=tr[2]:raise ValueError('Lost native score during acquisition scout')
    if term not in ('point','five_and_powered'):term='censored'
    offers={v['leg']:v for v in placements['delivered']};off={}
    for side,b in collected.items():
        j=b.packet['start_near'];o=offers.get(j)
        if o:
            b.packet.update(dict(input_sha256=C.mixed.h.arrival(a.events,o),original_paid=bool(o['near_landed']),
                                 original_answer=bool(o['near_landed'] and j+1 in offers)))
            off[side]=b
    return dict(offers=all_,stop=term,own=tr[1],far=tr[2],receipts=list(offers),evidence_sha256=digest_json(a.events)),off


def branch(a,res,b,actor,w):
    cam,rig,stride,lo,hi=res
    eye,p=b.restore(a,rig); ref=p['ref'].copy();actor.restore(p['prior'])
    tr=[p['serve'],p['start_near'],p['start_far'],False]
    t0=p['t'];j=p['start_near'];start=len(a.events);u=[];sx=[];stop='censored'
    powered0=False;n=0
    for tick in range(t0,t0+330):
        if tick==t0:q,x=p['q'],p['x']
        else:q=a.joints.copy();x=MP.observed(eye,tick,cam.capture() if tick%2==0 else None,q)
        actor.w=np.zeros(t.SHAPE) if powered0 else w
        cmd,_,_=actor.command(x,q,ref,stride,lo,hi);u.append(cmd.tolist())
        ref=np.clip(ref+cmd*stride,lo,hi)
        z=a.exchange(cmd,MP.FAR_COMMAND);next_flags(z,tr)
        powered0=bool(tr[1]>j and tr[2]>j+1)
        if tr[3]:stop='point';break
        if tr[1]>=j+3 and tr[2]>=j+4:stop='three_and_powered';break
        if z[2] or z[3]:break
    d={q['leg']:q for q in a.point_placements()['delivered']};o=d.get(j)
    fp=C.mixed.h.arrival(a.events,o) if o else None
    if fp!=p['input_sha256']:
        raise ValueError('Branch did not keep the same actual physical incoming')
    paid=bool(o['near_landed']);answered=bool(paid and j+1 in d)
    off=[v for a0,v in d.items() if a0>=j and v['near_landed']]
    return dict(incoming_sha256=fp,own=tr[1]-j,powered=sum(o0['leg']+1 in d for o0 in off),paid=paid,answer=answered,
                stop=stop,actual_touch=o['near_contact'],delta=max(actor.delta,default=0.),
                actions=u,native_events=a.events[start:],physical_clocks=len(u))


def physical(spec):
    c,shot,ax,w=spec;a,r,p,_,_=WORLD
    clock=process_time();base,states=scout(a,r,p,c,shot,np.asarray(ax));pairs=[]
    for side,b in states.items():
        zero=branch(a,r,b,p,np.zeros(t.SHAPE));candidate=branch(a,r,b,p,np.asarray(w).reshape(t.SHAPE))
        if zero['paid']!=b.packet['original_paid'] or zero['answer']!=b.packet['original_answer']:
            raise ValueError('Zero branch did not reproduce the actual public-state scout')
        p0=b.packet;pairs.append(dict(cue=side,leg=p0['start_near'],tick=p0['t'],key=p0['key'],camera=p0['x'].tolist(),
                                      q=p0['q'].tolist(),reference=p0['ref'].tolist(),distance=p0['distance'],
                                      original=zero,candidate=candidate))
    return dict(id=c['id'],scout=base,actually_paired=pairs,cpu_s=process_time()-clock)


def acquire(cores):
    p=seal();d=p['decks']['practice'];w=_read(SEED_MAP)['weights'];pin=_hash(PLAN)
    trials=_read(PRACTICE) if PRACTICE.exists() else dict(protocol=pin,rows=[])
    if trials['protocol']!=pin:raise ValueError('Cannot change measured practice on recovery')
    done={q['id']:q for q in trials['rows']};recs=d['shots']
    args=[(c,recs[str(c['id'])],p['anchor_public'],w) for c in d['assessment'] if c['id'] not in done];ctx=get_context('spawn')
    with ctx.Pool(len(cores),initializer=init,initargs=(tuple(cores),ctx.Value('i',0))) as P:
        for v in P.imap_unordered(physical,args,chunksize=1):
            done[v['id']]=v
            _write(PRACTICE,dict(protocol=pin,rows=[done[c['id']] for c in d['assessment'] if c['id'] in done]))
            print('TT433 practice',len(done),v['id'],v['scout']['own'],[(q['leg'],q['original']['answer'],q['candidate']['answer'],
                    q['original']['own'],q['candidate']['own']) for q in v['actually_paired']],flush=True)


def case_reward(o):
    return float(o['paid']+.72*o['answer']+.19*max(0,o['own']-1)+.17*max(0,o['powered']-int(o['answer'])))


def fit():
    p=seal();a=_read(PRACTICE);groups=p['decks']['practice']['assessment'];b=[]
    if a['protocol']!=_hash(PLAN) or [v['id'] for v in a['rows']]!=[v['id'] for v in groups]:
        raise ValueError('All physically assigned practice starts must have their natural result')
    counts=Counter();support=[]
    for r in a['rows']:
        for x in r['actually_paired']:
            a1,a2=x['original'],x['candidate']
            counts['actual_pairs']+=1;counts[x['cue']]+=1
            if any(v['stop']=='censored' for v in (a1,a2)):counts['censored']+=1;continue
            if a1['incoming_sha256']!=a2['incoming_sha256']:raise ValueError('Learner cannot fit a different ball')
            g=not a1['paid'] and a2['paid'] and a2['answer']
            loss=(a1['paid'] and not a2['paid']) or (a1['answer'] and not a2['answer'])
            counts.update(dict(gains=g,losses=loss,original_paid=a1['paid'],candidate_paid=a2['paid'],
                               original_powered=a1['answer'],candidate_powered=a2['answer']))
            support.append(dict(id=r['id'],leg=x['leg'],signed=case_reward(a2)-case_reward(a1),gain=g,loss=loss,
                                protection=a1['paid'] and a1['answer'],key=x['key']))
    advanced=len({v['id'] for v in support if v['gain']})>=2 and len({v['id'] for v in support if v['protection']})>=3
    r=Gate(support)
    use=[(s,r(np.asarray(s['key']),except_id=s['id'])) for s in support];fit_use=[s for s,g in use if g>.49]
    promote=bool(advanced and sum(s['signed'] for s in fit_use)>0 and any(s['gain'] for s in fit_use))
    out=dict(protocol=_hash(PLAN),practice_sha256=_hash(PRACTICE),count=dict(counts),support=support,
             distinct_gain_starts=sorted({x['id'] for x in support if x['gain']}),
             loo_full_gate_signed_delta=sum(s['signed'] for s in fit_use),loo_supported=len(fit_use),
             outcome_eligible=advanced,advance=promote,role='No new coefficients in seed outcome map; continuous locality learned only')
    _write(FIT,out);print('TT433 acquisition',dict(counts),'leave-one-release',out['loo_supported'],out['loo_full_gate_signed_delta'],
                          'advance',promote,flush=True);return out


class Gate:
    """Bounded kernel advantage with close positive support, indexed by current public values."""
    def __init__(self,support):
        self.v=np.asarray([r['key'] for r in support]);self.a=np.asarray([r['signed'] for r in support])
        self.ids=np.asarray([r['id'] for r in support]); self.pos=np.asarray([r['gain'] for r in support],dtype=bool)
    def __call__(self,k,except_id=None):
        if not len(self.a):return 0.
        ix=self.ids!=except_id if except_id is not None else np.ones(len(self.a),dtype=bool)
        d=np.linalg.norm(self.v[ix]-k,axis=1);x=self.a[ix];positive=self.pos[ix]
        if not len(d) or not np.any(positive):return 0.
        w=np.exp(-.5*(d/H)**2)*t.old.smooth((K-d)/.85)
        a=float(w@x)/(.62+float(np.sum(w)));near=float(min(d[positive]))
        return float(t.old.smooth((a-.095)/.29)*t.old.smooth((1.45-near)/.48))


class Local(t.old.Feedback):
    def __init__(self,role,fit_state):
        self.role=role;self.rule=Gate(fit_state['support']);self.learned=np.asarray(_read(SEED_MAP)['weights'])
        super().__init__(np.zeros(t.SHAPE),None if role=='original' else digest_json(dict(role=role,fit=_hash(FIT),seed=_hash(SEED_MAP))))
    def begin(self):
        super().begin();self.gain=0.;self.enrollment=[]
    def command(self,x,q,ref,stride,lo,hi):
        if x is not None and (x[4]>.45 or (x[1]>-.49 and x[4]<-1.15)):self.gain=0.
        if not self.latched and t.old.can_latch(x):
            k=key(x,q,ref,self.prev_q);g=1. if self.role=='global' else self.rule(k) if self.role=='local' else 0.
            self.gain=g;self.enrollment.append(dict(tick=self.t+1,gain=g,camera=x.tolist(),encoder=q.tolist()))
        self.w=self.learned*self.gain
        return super().command(x,q,ref,stride,lo,hi)


def final(stage,role):
    p=seal();m=_read(FIT)
    if not m['advance']:return None
    if stage=='normal' and not _read(ROOT/'neighbor-results.json')['advance']:return None
    d=p['decks'][stage];judge=C.teacher.game;reader=Local(role,m)
    f=ROOT/f'{stage}-{role}.json.gz';loop=D.play(reader)
    ap=Namespace(n=N[stage],mode='frozen',deck='assessment',cap=d['cap'],feeds=G.FEEDS,resume=f.exists())
    def rec(path):
        if Path(path)!=G.FEEDS:raise ValueError('Unexpected recorded measurement')
        return {int(k):v for k,v in d['shots'].items()}
    def instr(*a,**kw):
        q=loop(*a,**kw);q['tt433']=dict(gates=reader.enrollment[:],changed=len(reader.delta),max_delta=max(reader.delta,default=0.))
        return q
    with (C.speed.enabled(),patch.object(C.core,'draw',C.central_draw),patch.object(judge,'full',C.core),
          patch.object(MP,'measured_launches',rec),patch.object(MP,'DeepField',lambda *a,**kw:None),
          patch.object(MP,'play',instr)):
        judge.evaluate(ap,t.old.source.earlier.SOURCE,ROOT/f'{stage}-plan.json',f,'full',D.Checkpoint)
    data=C.mixed.h.finished(f,N[stage])
    if data['cards']!=d['assessment'] or any(q['tt386']['policy_sha256']!=reader.policy_hash for q in data['rows']):
        raise ValueError('Whole-point grade used a different roster or feedback rule')
    return data


def grade(stage):
    p=seal();m=_read(FIT)
    data={};stats={}
    out=dict(protocol=_hash(PLAN),fit=_hash(FIT),gate_advanced=m['advance'])
    if m['advance']:
        arms=('original','local','global') if stage=='neighbor' else ('original','local')
        for k in arms:
            path=ROOT/f'{stage}-{k}.json.gz';d=C.mixed.h.finished(path,N[stage]);data[k]=d
            rr=[grading.tally(x,'central') for x in d['rows']]
            tally=Counter()
            for r in rr:tally.update(r['counts']);r.pop('exact_inputs')
            own=[x['return_count'][0] for x in rr];far=[x['return_count'][1] for x in rr]
            stats[k]=dict(own=own,far=far,count=dict(tally),median=float(np.median(own)),zero=sum(s==0 for s in own),
                          five=sum(s>=5 for s in own),ten=sum(s>=10 for s in own),tape_sha256=_hash(path),
                          activations=sum(q['tt433']['changed'] for q in d['rows']),physical=rr)
        common={k:pairing.paired(data['original'],data[k]) for k in arms if k!='original'}
        a,b=stats['original'],stats['local']
        out.update(roles=stats,exact=common,advance=bool(b['activations'] and b['median']>=a['median'] and b['zero']<=a['zero']
                   and sum(b['own'])>sum(a['own']) and common['local']['strict_pay_transitions'].get('01',0)>=1
                   and not common['local']['strict_pay_transitions'].get('10',0)))
    else:out['advance']=False
    _write(ROOT/f'{stage}-results.json',out);return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('run',choices=('seal','acquire','fit','neighbor-grade','normal-grade',
                                                 'neighbor-original','neighbor-global','neighbor-local','normal-original','normal-local'))
    a.add_argument('--cores',nargs='+',type=int,default=[2,4]);q=a.parse_args()
    if q.run=='seal':seal()
    elif q.run=='acquire':acquire(q.cores)
    elif q.run=='fit':fit()
    else:
        stage,role=q.run.split('-')
        if role=='grade':grade(stage)
        else:final(stage,role)
