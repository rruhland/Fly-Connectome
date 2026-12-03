"""Optimize direct motor feedback on uninterrupted powered multi-return points."""
from argparse import ArgumentParser,Namespace
from collections import Counter
from pathlib import Path
from multiprocessing import get_context
from time import perf_counter,process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt431_reward_feedback as old
from . import tt391_residual_report as paired, tt399_central_report as grading
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt432_multireturn_feedback')
PLAN=ROOT/'protocol.json';HELD=ROOT/'held-plan.json';BEST=ROOT/'checkpoint.json'
C,G,MP,D=old.C,old.G,old.MP,old.D
ARCHIVE={'tt411':old.source.ARCHIVE,'tt419':Path('artifacts/tt419_signed_motor/held-zero.json.gz'),
         'tt431':old.ROOT/'held-zero.json.gz'}
GENS=8
N_HELD=20
MAX_OWN=5
SHAPE=old.SHAPE
SEED=4321203
WORLD=None


def historical():
    p=old.seal(); prior={q['id'] for group in p['source_roles'].values() for q in group};out={'hard':[],'long':[]}
    for label,path in ARCHIVE.items():
        d=_read(path)
        for j,(c,r) in enumerate(zip(d['cards'],d['rows'],strict=True)):
            if r['tt386']['policy_sha256']!=_hash(old.source.BASE):
                raise ValueError('History must use only the unchanged TT411 actor')
            own=r['score']['learner'];far=r['score']['opponent']
            if own not in (0,1) and own<4 or not far:continue
            k='hard' if own<=1 else 'long'
            out[k].append(dict(id=c['id'],card=c,shot=r['shot'],archive=label,j=j,prior_own=own,prior_far=far,
                               used_in_tt431_training=c['id'] in prior,band=k))
    rng=np.random.default_rng(SEED)
    train={};val=[]
    for k,rr in out.items():
        v=rng.permutation(len(rr)); vv=[rr[i] for i in v if not rr[i]['used_in_tt431_training']][:4]
        if len(vv)!=4:raise ValueError('Need four held-back baseline histories per stratum')
        train[k]=[rr[i] for i in v if rr[i]['id'] not in {w['id'] for w in vv}][:12 if k=='hard' else 10]
        val+=vv
    return train,val


def new_draws(reused):
    ref=C.mixed.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool();deny.update(v['id'] for v in reused)
    for f in G.manifests(before=432):
        for r in G.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def fp(i):return digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'})
    shapes={fp(i) for i in deny if i in raw};allowed=[]
    for i in sorted(ref.eligible(raw,deny,bounds)):
        if i%16!=10 or fp(i) in shapes:continue
        shapes.add(fp(i));allowed.append(i)
    rng=np.random.default_rng(SEED+1)
    def seed():
        while (z:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(z);return z
    cand=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
          for j,i in enumerate(rng.permutation(allowed).tolist()[:144])]
    cand.sort(key=lambda z:C.central_draw(z,0)[0]);gr=[list(rng.permutation(b)) for b in np.array_split(np.arange(len(cand)),4)]
    c=lambda i:cand[int(i)]
    held=[c(v) for g in gr for v in g[:5]]; rng.shuffle(held)
    fresh=[c(v) for g in gr for v in g[5:9]];rng.shuffle(fresh)
    val=[c(g[9]) for g in gr];rng.shuffle(val)
    def specimen(c,j,band):
        return dict(id=c['id'],card=dict(c,index=j),shot=ref.rotate(raw[c['id']]),band=band,archive=None)
    fresh=[specimen(v,j,'new') for j,v in enumerate(fresh)]
    validate=[specimen(v,j,'new-held-back') for j,v in enumerate(val)]
    cards=[dict(v,index=j) for j,v in enumerate(held)]
    return fresh,validate,dict(assessment=cards,shots={str(c['id']):ref.rotate(raw[c['id']]) for c in cards},cap=G.CAP)


def enroll():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('An enrolled source changed')
        return p
    arch,valid=historical();fresh,new_val,deck=new_draws(arch['hard']+arch['long']+valid)
    ROOT.mkdir(exist_ok=True,parents=True);_write(HELD,deck)
    rng=np.random.default_rng([SEED,3]); schedule=[]
    def cycles(a,total):
        z=[]
        while len(z)<total:z.extend(rng.permutation(len(a)).tolist())
        return z[:total]
    h=cycles(arch['hard'],GENS*2);l=cycles(arch['long'],GENS*2)
    for g in range(GENS):
        # Fixed balanced cohorts, common original continuous opponent streams in every comparison.
        # No actual score/delivery filtering on the new invitations.
        ph=[arch['hard'][h[2*g]],arch['hard'][h[2*g+1]]]
        pl=[arch['long'][l[2*g]],arch['long'][l[2*g+1]]]
        if ph[0]['id']==ph[1]['id']:
            ph[1]=next(x for x in arch['hard'] if x['id']!=ph[0]['id'])
        if pl[0]['id']==pl[1]['id']:
            pl[1]=next(x for x in arch['long'] if x['id']!=pl[0]['id'])
        schedule.append([*ph,*pl,*fresh[2*g:2*g+2]])
    p=dict(schema='tt432-direct-reward-continuation',practice_batches=schedule,validation=valid+new_val,held=deck,
           method='Eight generations of eight feedback maps per population; each member plays six common '
                  'random-number starts in that generation. Archives TT411/TT419/TT431 are previously played baselines, not fresh. '
                  'Two historical hard, two historical long and two genuinely new continuous compact physical starts per generation. '
                  'One uninterrupted native point to native ending or five official own scores and actual powered fifth reply. '
                  'No new draw or until-success selection for a failing game.',
           reward='Up to five real own returns, more for actual successive powered replies. No credit from simulated geometry, '
                  'body position or teacher estimates. Retain all far failures. A terminal friendly score without an '
                  'actual powered reply remains legal, but cannot add continuation credit.',
           select='Retain the last validated incumbent. A new candidate must add at least two empirical powered replies in aggregate '
                  'on the same fixed 12 validation starts relative to original and improve the incumbent, with no reduction vs original '
                  'in median legal count, number reaching five, or number reaching one. Keep original full point results. '
                  'No fit or choice on 20 distinct untouched future naturally terminated points.',
           bounds='Compact TT399 central draws unchanged for course, validation and fresh exam. No testing wider until a reliable '
                  'typical full-game result, no backprop or teacher/planner in near controller.',
           pins={str(v):_hash(v) for v in [Path(__file__),Path(old.__file__),old.source.BASE,old.PLAN,
                                         HELD,C.PLAN,C.MODEL,C.core.ATLAS,G.COURSE.OPTIC,G.FEEDS,*ARCHIVE.values()]})
    _write(PLAN,p)
    print('TT432 sealed',[[(q['id'],q['band']) for q in g] for g in schedule],
          'validation',[q['id'] for q in p['validation']],'fresh',[q['id'] for q in deck['assessment']],flush=True)
    return p


def world_init(cores,counter):
    global WORLD
    with counter.get_lock(): k=counter.value;counter.value+=1
    os.sched_setaffinity(0,{cores[k%len(cores)]})
    p=enroll();d={k:_read(v) for k,v in ARCHIVE.items()};ready=d['tt411']['ready']
    s=C.speed.enabled();s.__enter__()
    j=patch.object(C.core,'draw',C.central_draw);j.__enter__()
    q=MP.centered(ready);q.__enter__(); a=C.core.arena();r=MP.resources(a)
    WORLD=(a,r,old.Feedback(),d,(s,j,q))
    return p


def play_trial(task):
    case,w=task;a,r,p,d,_=WORLD;cam,rig,stride,lo,hi=r
    start=process_time();c=case['card'];score_far=[];score_own=[];initial_serve=None;tape=[];point=None;stop=None
    a.launch(case['shot'],card=c);a.partner.reset(seed=c['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    ref=p.home.copy();p.begin();p.w=np.asarray(w).reshape(SHAPE);forced_zero=not np.any(p.w)
    source=d[case['archive']]['rows'][case['j']] if forced_zero and case['archive'] is not None else None
    for t in range(a.max_steps):
        q=a.joints.copy(); x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        u,_,_=p.command(x,q,ref,stride,lo,hi);tape.append(u.tolist())
        if source is not None and not np.array_equal(u,source['actions'][t]):
            raise ValueError(f'Incumbent disagrees with the exact original signed prefix at {case["id"]}/{t}')
        z=a.exchange(u,MP.FAR_COMMAND)
        ref=np.clip(ref+u*stride,lo,hi)
        for e in z[-1]['events']:
            if e['kind']=='legal_return' and e['side']==1:
                if initial_serve is None:initial_serve=e['time']
                else:score_own.append(e['time'])
            if e['kind']=='legal_return' and e['side']==-1:score_far.append(e['time'])
            if e['kind']=='point':point=e
        if point is not None:stop='point';break
        if len(score_own)>=MAX_OWN and len(score_far)>MAX_OWN:stop='five_and_powered';break
        if z[2] or z[3]:stop='censored';break
    if stop is None:stop='censored'
    places=a.point_placements();delivered=places['delivered'];native=MP.audit(a.events,opening_side=1)
    if native['learner']!=len(score_own) or native['opponent']!=len(score_far):
        raise ValueError('Game and independent scalar referee counts disagree')
    if source is not None and digest_json(a.events)!=digest_json([e for e in source['events'] if e['time']<=a.data.time+1e-8]):
        raise ValueError(f'Incumbent achieved different native prefix on archival start {case["id"]}')
    paid=sum(int(q['near_landed']) for q in delivered);avail={v['leg'] for v in delivered}
    if paid!=len(score_own) or len(delivered)!=len(score_far):raise ValueError('Lost a physical receipt')
    answered=sum(bool(v['near_landed']) and v['leg']+1 in avail for v in delivered)
    far_fail=Counter()
    for j,o in enumerate(places['requested']):
        if o['leg'] in avail:continue
        last=places['requested'][j+1]['time_s'] if j+1<len(places['requested']) else float('inf')
        fed=any(t is not None and o['time_s']<=t<last for t in [initial_serve,*score_own])
        flag='eligible' if fed else 'without_feed'
        if stop=='five_and_powered':flag='not_reached_'+flag
        far_fail[flag]+=1
    opening=next((v for v in delivered if v['leg']==0),None)
    uid=C.mixed.h.arrival(a.events,opening) if opening else None
    return dict(id=case['id'],own=len(score_own),far=len(score_far),power=answered,stop=stop,point=point,
                far_failed=dict(far_fail),exact_opening=uid,opening_paid=bool(opening and opening['near_landed']),
                opening_answer=bool(opening and opening['near_landed'] and 1 in avail),
                material=len(p.delta),max_rate_change=max(p.delta,default=0.),
                ticks=len(tape),cpu_s=process_time()-start,simulation_s=a.data.time,actions=tape,events=a.events,
                plan_requests=places['requested'])


def reward(r):
    own=min(MAX_OWN,r['own']);reply=min(MAX_OWN,r['power'])
    return own+.60*reply+.25*max(0,reply-1)+.4*(reply>=MAX_OWN)-1.25*(r['stop']=='censored')


def fitness(rows):
    return float(np.mean([reward(r) for r in rows]))


def aggregate(rows):
    own=[r['own'] for r in rows]; power=[r['power'] for r in rows];fail=Counter()
    for r in rows:fail.update(r['far_failed'])
    return dict(own=own,power=power,far=[r['far'] for r in rows],median=float(np.median(own)),
                zeros=sum(q==0 for q in own),five=sum(q>=5 for q in own),
                points=sum(x['stop']=='point' for x in rows),far_fail=dict(fail),reward=fitness(rows),
                capped=sum(x['stop']=='five_and_powered' for x in rows),censored=sum(x['stop']=='censored' for x in rows))


def promote(entry,a,b):
    return bool(sum(b['power'])>=sum(entry['power'])+2 and b['reward']>a['reward']+.001
                and b['median']>=entry['median'] and b['zeros']<=entry['zeros']
                and b['five']>=entry['five'] and not b['censored'])


def train(cores):
    p=enroll(); pin=_hash(PLAN);begin=perf_counter();zero=np.zeros(SHAPE);mean=zero.copy()
    sigma=np.broadcast_to(old.WIDTH,SHAPE).copy()*.76
    best=zero.copy();best_g=None;line=[];ctx=get_context('spawn')
    bpath=ROOT/'starting-controls.json.gz'
    distinct={x['id']:x for d in [*p['practice_batches'],p['validation']] for x in d}
    with ctx.Pool(len(cores),initializer=world_init,initargs=(tuple(cores),ctx.Value('i',0))) as ot:
        def matched(candidates,cases):
            n=len(cases);all_=ot.map(play_trial,[(c,w) for w in candidates for c in cases],chunksize=1)
            return [all_[i:i+n] for i in range(0,len(all_),n)]
        if bpath.exists():
            d=_read(bpath)
            if d['protocol']!=pin:raise ValueError('Different archived baseline')
        else:
            partial=ROOT/'starting-controls-partial.json.gz'
            saved=_read(partial) if partial.exists() else dict(protocol=pin,rows=[])
            if saved['protocol']!=pin or any(x['id'] not in distinct for x in saved['rows']):
                raise ValueError('Different recorded start on baseline recovery')
            done={x['id']:x for x in saved['rows']}
            remaining=[(v,zero) for j,v in distinct.items() if j not in done]
            for v in ot.imap_unordered(play_trial,remaining,chunksize=1):
                done[v['id']]=v
                _write(partial,dict(protocol=pin,rows=list(done.values())))
            r=[done[i] for i in distinct]
            d=dict(protocol=pin,rows=r)
            _write(bpath,d)
            partial.unlink(missing_ok=True)
            print('TT432 baseline frozen',len(r),'native points',sum(x['stop']=='point' for x in r),
                  'five answered',sum(x['stop']=='five_and_powered' for x in r),flush=True)
        base={r['id']:r for r in d['rows']}
        if set(base)!=set(distinct) or any(r['stop']=='censored' for r in base.values()):raise ValueError('Missing or censored baseline')
        val=p['validation'];validation=[base[x['id']] for x in val];entry=aggregate(validation);inc=entry
        for g,batch in enumerate(p['practice_batches'],1):
            f=ROOT/f'generation-{g}.json.gz'; clock=perf_counter()
            if f.exists():
                d=_read(f)
                if d['protocol']!=pin or d['measured_batch']!=[q['id'] for q in batch] or not np.array_equal(d['challenge_incumbent'],best):
                    raise ValueError('The carried full physical rollout state changed')
            else:
                rng=np.random.default_rng([SEED,g]);directions=rng.normal(size=(3,*SHAPE))*sigma
                variants=[best,mean]+[np.clip(mean+sig*z,-1.05,1.05) for z in directions for sig in (1.,-1.)]
                actual=matched(variants,batch);ref=[base[x['id']] for x in batch];before=fitness(ref)
                for played in actual:
                    if any(a['exact_opening']!=b['exact_opening'] for a,b in zip(played,ref,strict=True)):
                        raise ValueError('Candidate changed the actual incoming before it could act')
                if g==1 and any(u['actions']!=v['actions'] or digest_json(u['events'])!=digest_json(v['events'])
                                for u,v in zip(actual[0],ref,strict=True)):
                    raise ValueError('Zero-feedback same exact native path test failed')
                scores=[float(fitness(v)-before-.010*np.mean(w*w)) for v,w in zip(actual,variants,strict=True)]
                rank=[int(i) for i in np.argsort(scores)[::-1]]
                ranks=rank[:3];elite=np.average([variants[i] for i in ranks],axis=0,weights=[.54,.30,.16])
                future=.53*mean+.47*elite
                v=np.sqrt(np.average([(variants[i]-elite)**2 for i in ranks],axis=0,weights=[.54,.30,.16]))
                step=np.clip(.82*sigma+.27*v,.43*old.WIDTH,1.20*old.WIDTH)
                i=rank[0];w=variants[i];exam=matched([w],val)[0]
                if any(v['exact_opening']!=base[v['id']]['exact_opening'] for v in exam):
                    raise ValueError('Validation opening diverged on the protected cohort')
                new=aggregate(exam);adv=promote(entry,inc,new)
                d=dict(protocol=pin,generation=g,measured_batch=[x['id'] for x in batch],challenge_incumbent=best.tolist(),
                       candidate_weights=np.asarray(variants).tolist(),trials=actual,scored=scores,elite=rank,
                       chosen=w.tolist(),next_centre=future.tolist(),next_sigma=step.tolist(),
                       validation=exam,validation_stats=new,promoted=adv,wall_s=perf_counter()-clock)
                _write(f,d)
            if d['promoted']:
                best=np.asarray(d['chosen']);inc=d['validation_stats'];best_g=g
            mean=np.asarray(d['next_centre']);sigma=np.asarray(d['next_sigma'])
            line.append(dict(generation=g,evidence_sha256=_hash(f),promoted=d['promoted'],validation=d['validation_stats'],
                             best_batch_delta=max(d['scored']),source=d['measured_batch']))
            ans=dict(protocol=pin,controls_sha256=_hash(bpath),history=line,selected_generation=best_g,weights=best.tolist(),
                     entrance=entry,chosen_validation=inc,completed=g==GENS,wall_s=perf_counter()-begin)
            _write(BEST,ans)
            print('TT432 generation',g,'best six-start delta',round(max(d['scored']),3),
                  'validation',d['validation_stats'],'promoted',d['promoted'],flush=True)
    return ans


def complete(role):
    p=enroll();gate=_read(BEST)
    if not gate['completed'] or gate['selected_generation'] is None:return None
    deck=p['held'];f=ROOT/f'held-{role}.json.gz';judge=C.teacher.game
    active=old.Feedback(None if role=='original' else gate['weights'],None if role=='original' else _hash(BEST))
    args=Namespace(n=N_HELD,mode='frozen',deck='assessment',cap=deck['cap'],feeds=G.FEEDS,resume=f.exists())
    loop=D.play(active)
    def marked(*a,**kw):
        z=loop(*a,**kw);z['tt432']=dict(issued_residual_clocks=len(active.delta),max_rate_change=max(active.delta,default=0.))
        return z
    def records(path):
        if Path(path)!=G.FEEDS:raise ValueError('Wrong measured catalogue')
        return {int(k):v for k,v in deck['shots'].items()}
    with (C.speed.enabled(),patch.object(C.core,'draw',C.central_draw),patch.object(judge,'full',C.core),
          patch.object(MP,'measured_launches',records),patch.object(MP,'DeepField',lambda *a,**kw:None),
          patch.object(MP,'play',marked)):
        judge.evaluate(args,old.source.earlier.SOURCE,HELD,f,'full',D.Checkpoint)
    d=C.mixed.h.finished(f,N_HELD)
    if d['cards']!=deck['assessment'] or any(r['tt386']['policy_sha256']!=active.policy_hash for r in d['rows']):
        raise ValueError('Final full assessment changed assigned draws or trained model')
    return d


def report():
    p=enroll();s=_read(BEST);out=dict(protocol=_hash(PLAN),state=s,checkpoint=_hash(BEST))
    if s['selected_generation'] is not None:
        paths=[ROOT/f'held-{role}.json.gz' for role in ('original','learned')]
        data=[C.mixed.h.finished(f,N_HELD) for f in paths]
        roles=[]
        for f,d in zip(paths,data,strict=True):
            if d['cards']!=p['held']['assessment']:raise ValueError('Not the finished independent roster')
            g=[grading.tally(r,'central') for r in d['rows']]
            C0=Counter()
            for r in g:C0.update(r['counts']);r.pop('exact_inputs')
            own=[r['return_count'][0] for r in g];far=[r['return_count'][1] for r in g]
            if any(r['tt243']['stop']!='point' for r in d['rows']):raise ValueError('Unresolved final complete game')
            roles.append(dict(tape_sha256=_hash(f),counts=dict(C0),scores=own,far=far,
                              median=float(np.median(own)),zero=sum(v==0 for v in own),
                              at_least_five=sum(v>=5 for v in own),at_least_ten=sum(v>=10 for v in own),native=g,
                              cpu_s=sum(x['runtime_cpu_s'] for x in d['rows']),simulation_s=sum(x['tt243']['native_game_s'] for x in d['rows']),
                              issued_corrections=sum(x['tt432']['issued_residual_clocks'] for x in d['rows'])))
        out['held']=roles;out['actual_exact_pairs']=paired.paired(*data)
    _write(ROOT/'results.json',out);return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('run',choices=('seal','train','original','learned','report'))
    a.add_argument('--cores',nargs='+',type=int,default=[0,1,2,4]);s=a.parse_args()
    if s.run=='seal':enroll()
    elif s.run=='train':train(s.cores)
    elif s.run=='report':report()
    else:complete(s.run)
