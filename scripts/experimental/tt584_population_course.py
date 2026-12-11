"""Native iterative parameter-space training for a single direct TT553 residual."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt584_population_motor as M, tt562_rehearsal_course as R
from . import tt556_relative_replication as H, tt568_full_streaks as F
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

C=M.C
A=C.A
ROOT=M.ROOT
PLAN=ROOT/'protocol.json'
PARITY=ROOT/'parity.json'
FINAL=ROOT/'endpoint.json'
REPORT=ROOT/'results.json'
SEED=5841203
GENERATIONS=6
WIDTHS=('compact','lateral')
BASE='parent'
DIRECTIONS=4
SIGMA=.125
STEP=.108


def old_rosters():
    protect=A.check()
    held=[dict(x,bank='held',source_sha256=_hash(Path(x['source']))) for x in protect['retention']]
    used={pt['card']['id']for x in held for pt in _read(Path(x['source']))['points']}
    used.update(M.setup()['source_ids'])
    h=H.seal()
    f=F.check()
    origins=dict(protect['retention_origins'],from556=h['decks']['fresh'],from568=f['deck'])
    choices={}
    for x in (*R.check()['old']['search'],*R.check()['old']['repeat'],*R.check()['old']['validation']):
        choices[x['id']]=x
    for i in range(24):
        for key,path in (('from556',H.path('fresh',i,'learned')),('from568',F.path('fresh',i,'tt553'))):
            if not path.exists():continue
            c=origins[key]['assessment'][i]
            choices.setdefault(c['id'],dict(id=c['id'],width=c['exposure'],key=key,
                                        original_index=i,source=str(path)))
    pool={w:[]for w in WIDTHS}
    for q in sorted(choices.values(),key=lambda z:digest_json([SEED,z['id']])):
        path=Path(q['source']);row=_read(path);own={pt['card']['id']for pt in row['points']}
        if not row['complete'] or row['returns']<3 or own&used:continue
        A.S.match.verify_stream(row,origins[q['key']],q['original_index'])
        pool[q['width']].append(dict(q,bank='old',n=row['returns'],source_sha256=_hash(path)))
        used|=own
    if min(len(x)for x in pool.values())<6:
        raise ValueError('Not enough unique previously paid physical games for TT584 rehearsal')
    # Include older extended continuations, but interleave with quite ordinary successes.
    rehearsal=[]
    for w in WIDTHS:
        q=pool[w];larger=sorted(q,key=lambda z:-z['n'])[:4]
        rest=[x for x in q if x not in larger]
        a=[x for pair in zip(rest[:4],larger,strict=False)for x in pair]
        rehearsal.append(a+[x for x in q if x not in a])
    return origins,held,rehearsal


def seal():
    if PLAN.exists():return check()
    basis=M.setup()
    origins,held,rehearsal=old_rosters()
    with patch.multiple(R,ROOT=ROOT,NEW={'practice':48,'fresh':24},SEED=SEED):
        decks,n=R.fresh_decks()
    def case(key,i):
        c=decks[key]['assessment'][i]
        return dict(id=c['id'],index=i,width=c['exposure'],bank=key)
    schedule=[]
    for g in range(GENERATIONS):
        first=8*g
        old=[q[g%len(q)]for q in rehearsal]
        confirm=[q[(g+6)%len(q)]for q in rehearsal]
        if {q['id']for q in old}&{q['id']for q in confirm}:
            confirm=[q[(g+3)%len(q)]for q in rehearsal]
        schedule.append(dict(main=[case('practice',i)for i in range(first,first+6)]+old,
                             confirmation=[case('practice',i)for i in range(first+6,first+8)]+confirm))
    train_ids={x['id']for g in schedule for k in g for x in g[k]}
    assert not train_ids&{x['id']for x in held}
    assert not train_ids&{x['id']for x in decks['fresh']['assessment']}
    assert not train_ids&set(basis['source_ids'])
    assets=[Path(__file__),Path(M.__file__),M.BASIS,Path(C.__file__),Path(A.roi.__file__),
            Path(A.roster.H.live.__file__),Path(M.body.__file__),C.A.skill.P.TRAIN,
            A.S.V.CAM_CHECKPOINT]
    p=dict(schema='tt584-iterative-native-parameter-space-v1',verified_registry_inputs=n,
           runtime='literal TT553 plus one smooth current stereo/encoder-conditioned joint-feedback field; exact no-op if zero, camera missing, or not incoming',
           train_mode='matched physical whole streaks for every alternative, not online single-stream; no checkpoints/rewinds inside games',
           dimensions=M.DIM,seed=SEED,generations=GENERATIONS,directions=DIRECTIONS,initial_scale=SIGMA,
           trust=STEP,registered=schedule,old_origins=origins,decks=decks,
           exams=dict(fresh=[case('fresh',i)for i in range(24)],retention=held),
           objective='Per-width mean [.70 I>=1 + .60 I>=2 + .32 I>=3 + .12 min(n,8)], plus .25 times weakest width. Old paid loss penalized using exact historical TT553 under same assigned physical stream. Full uncapped games kept.',
           optimizer='Four plus/minus common-random-number directions each round. First direction only of round zero is fit from actually signed enacted corrections of 15 older separate consented training streams. Top-three ARS spread-normalized finite differences yield an additional physically tested field. Independently confirm the single highest scoring actual whole-game policy, then advance or retain exact parent. Fixed six generations with distinct latest practice cards and no evaluation refit.',
           promotion='Test actual final nonzero accumulated center vs literal TT553 on all 24 prospective starts and 12 previously paid full streaks. A known payoff traded for another is not retention. Report raw scores, openings, real powered continuations, wins, no feeds, delivered absolute residual amplitude, budget, and retention.',
           pins={str(f):_hash(f)for f in assets})
    _write(PLAN,p)
    return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT584 frozen source differs: {f}')
    return p


def context(p,c):
    if c['bank']in p['decks']:return p['decks'][c['bank']],c['index']
    return p['old_origins'][c['key']],c['original_index']


def theta_hash(theta):
    return digest_json(np.asarray(theta,dtype=float).tolist())


def destination(stage,i,role):
    return ROOT/f'{stage}-{i:02d}-{role}.json.gz'


def stock(c):
    f=Path(c['source'])
    if _hash(f)!=c['source_sha256']:raise ValueError('Original paid skill tape changed')
    return _read(f)


def summarize(z):
    arrivals=[a for q in z['points']for a in rally_outcomes(q['events'])]
    d=[q.get('motor',{})for q in z['points']]
    material=sum(q.get('material',0)for q in d);eligible=sum(q.get('eligible',0)for q in d)
    energy=sum(q.get('energy',0.)for q in d)
    return dict(score=z['returns'],complete=z['complete'],opening=arrivals[0]['legal']if arrivals else None,
        powered=sum(a['powered']for a in arrivals),offers=len(arrivals),wins=sum(a['won_on_return']for a in arrivals),
        no_feeds=sum(not q['offers']for q in z['points']),boots=len(z['points']),
        first_action=d[0].get('first')if d else None,material=material,eligible=eligible,energy=energy,
        rms=float(np.sqrt(energy/max(1,5*eligible))),peak=max((q.get('peak',0.)for q in d),default=0.),
        cpu=sum(q['point_cpu_s']for q in z['points']),physical=sum(q['physical_s']for q in z['points']))


_W=None


def init(cores,ticket):
    global _W
    with ticket.get_lock():
        i=ticket.value
        ticket.value+=1
    os.sched_setaffinity(0,{cores[i]})
    A.S.C.worker([cores[i]])
    _W=(check(), M.MotorBasis(M.setup()))


def run(task):
    stage,i,c,role,theta=task
    p,b=_W
    d,k=context(p,c)
    f=destination(stage,i,role)
    key=dict(protocol=_hash(PLAN),role=role,stage=stage,index=i,id=c['id'],theta=theta_hash(theta))
    z=_read(f)if f.exists()else dict(**key,points=[],complete=False,returns=0)
    if any(z[a]!=v for a,v in key.items()):raise ValueError('Population resumption changed the physical assignment')
    A.S.match.verify_stream(z,d,k)
    while not (z['complete']or z.get('native_censored')):
        j=len(z['points'])
        card,shot=A.S.match.serve(d,k,j)
        actor=M.Player(theta,b)
        one=C.episode(card,shot,j,z['returns'],actor)
        one['motor']=actor.audit();z['points'].append(one)
        z.update(returns=one['closing_count'],complete=one['reason']=='arm_fault')
        if one['reason']=='timeout':z['native_censored']=True
        A.S.match.verify_stream(z,d,k);_write(f,z)
    s=summarize(z);s.update(tape=str(f),tape_sha256=_hash(f),id=c['id'])
    return i,role,s


def laws(x):
    return {k:np.asarray(v).tolist()for k,v in x.items()}


def pool_roll(executor,stage,cases,params,use_old_stock=False):
    rows=[{}for c in cases]
    fs=[]
    for i,c in enumerate(cases):
        order=list(params)
        j=i%len(order)
        for role in order[j:]+order[:j]:
            theta=params[role]
            if use_old_stock and 'source'in c and not np.any(theta):
                z=stock(c);s=summarize(z)
                s.update(tape=c['source'],tape_sha256=c['source_sha256'],id=c['id'],reuse=True)
                rows[i][role]=s
            else:fs.append(executor.submit(run,(stage,i,c,role,theta)))
    for f in as_completed(fs):
        i,r,s=f.result()
        rows[i][r]=s
        print(f'TT584 {stage}/{i:02} {r:8} {s["id"]:5} score={s["score"]:3} '
              f'paid={s["opening"]} changed={s["material"]:4} rms={s["rms"]:.4f} cpu={s["cpu"]:.2f}',flush=True)
    return rows


def parity(executor,p):
    if PARITY.exists():
        q=_read(PARITY)
        if q['protocol']!=_hash(PLAN):raise ValueError('Parity from another allocation')
        return q
    c=min(p['exams']['retention'],key=lambda q:abs(q['n']-4))
    theta=np.zeros(M.DIM)
    observed=pool_roll(executor,'parity',[c],{'zero':theta})[0]['zero']
    v=_read(Path(observed['tape']));z=stock(c)
    eq={k:digest_json([x[k]for x in v['points']])==digest_json([x[k]for x in z['points']])
         for k in ('card','shot','actions','events','placements')}
    if not all(eq.values())or v['returns']!=z['returns']or not v['complete']:
        raise ValueError('Zero residual exact ROI full native source did not repeat')
    q=dict(protocol=_hash(PLAN),source=c,observed=observed,exact=eq)
    _write(PARITY,q)
    print('TT584 commissioned after independent literal TT553 physical parity',eq,flush=True)
    return q


def utility(score):
    return .70*(score>=1)+.60*(score>=2)+.32*(score>=3)+.12*min(score,8)


def payoff(cases,rows,role):
    new={w:[]for w in WIDTHS};old={w:[]for w in WIDTHS}
    for c,r in zip(cases,rows,strict=True):
        q=r[role]
        if 'source'not in c:
            new[c['width']].append(utility(q['score']))
        else:
            s,n=q['score'],c['n']
            loss=(max(0,min(14,n)-min(14,s))/min(14,n))
            additional=.43*(q['opening']is not True)+.17*(n>=10 and s<5)
            improvement=.15*max(0,min(10,s)-min(10,n))/max(1,min(10,n))
            old[c['width']].append(loss+additional-improvement)
    mean=lambda q:float(np.mean(q))if q else 0.
    apparent={k:mean(v)for k,v in new.items()};ret={k:mean(v)for k,v in old.items()}
    value=mean(list(apparent.values()))+.25*min(apparent.values())-.75*mean(list(ret.values()))-.30*max(ret.values())
    return dict(value=value,new=apparent,old_loss=ret)


def applied(rows,roles):
    a=[r[k]for r in rows for k in roles]
    t=sum(s['eligible']for s in a);e=sum(s['energy']for s in a)
    return dict(rms=float(np.sqrt(e/max(1,5*t))),eligible=t,material=sum(s['material']for s in a),
                peak=max(s['peak']for s in a),cpu=sum(s['cpu']for s in a))


def step(basis,p,executor,g,theta,sigma):
    done=ROOT/f'generation-{g:02}.json'
    if done.exists():
        z=_read(done)
        if z['protocol']!=_hash(PLAN)or z['incoming_sha256']!=theta_hash(theta)or z['sigma']!=sigma:
            raise ValueError('Nonmatching predecessor on resume')
        return z
    t=perf_counter();rng=np.random.default_rng([p['seed'],g])
    rounds=p['registered'][g];main=rounds['main'];confirmation=rounds['confirmation']
    magnitude=.29
    raw=[basis.first if (j==0 and g==0)else rng.normal(size=M.DIM)for j in range(DIRECTIONS)]
    directions=[basis.unit(v)for v in raw]
    def bounded(v):
        return v*min(1.,magnitude/max(1.e-10,basis.rms(v)))
    params=laws({BASE:theta,**{f'{j}{l}':bounded(theta+s*sigma*v)
                     for j,v in enumerate(directions)for l,s in (('p',1.),('m',-1.))}})
    rows=pool_roll(executor,f'g{g:02}-main',main,params,use_old_stock=True)
    values={role:payoff(main,rows,role)for role in params}
    top=sorted(range(DIRECTIONS),key=lambda j:(-max(values[f'{j}{l}']['value']for l in ('p','m')),j))[:3]
    rewards=np.asarray([[values[f'{j}{l}']['value']for l in ('p','m')]for j in top])
    delta=sum(((pair[0]-pair[1])*directions[j] for j,pair in zip(top,rewards,strict=True)),start=np.zeros(M.DIM))
    delta=STEP*delta/(max(.07,float(np.std(rewards)))*len(top))
    delta=delta*min(1.,STEP/max(1.e-10,basis.rms(delta)))
    if basis.rms(delta)>.007:
        candidate=bounded(theta+delta)
        params['ars']=candidate.tolist()
        extra=pool_roll(executor,f'g{g:02}-fit',main,{'ars':candidate})
        for r,s in zip(rows,extra,strict=True):r.update(s)
        values['ars']=payoff(main,rows,'ars')
    winner=max((r for r in params if r!=BASE),key=lambda r:(values[r]['value'],r=='ars',r))
    first=values[winner]['value']-values[BASE]['value']
    q=pool_roll(executor,f'g{g:02}-verify',confirmation,{BASE:theta,winner:params[winner]},use_old_stock=True)
    follow={r:payoff(confirmation,q,r)for r in (BASE,winner)}
    subsequent=follow[winner]['value']-follow[BASE]['value']
    gains=applied(rows,[r for r in params if r!=BASE and r!='ars'])
    dose=applied(rows,[winner])
    lost=[c['id']for c,r in zip(confirmation,q,strict=True)if 'source'in c and
                              r[BASE]['opening']is True and r[winner]['opening']is not True]
    # Training-only guard: do not turn a previously paid verification opening into
    # a fault, and never adopt a field on its main panel alone.
    adopted=(first>.04 and subsequent>=-.08 and .65*first+.35*subsequent>.055 and not lost
             and dose['material']>=12)
    out=np.asarray(params[winner])if adopted else theta
    sigma_next=float(np.clip(sigma*(1.17 if gains['rms']<.047 else .90 if gains['rms']>.145 else 1.),.082,.185))
    z=dict(protocol=_hash(PLAN),generation=g,incoming_sha256=theta_hash(theta),sigma=sigma,next_sigma=sigma_next,
       direction=[v.tolist()for v in directions],params=params,main=rows,confirmation=q,
       value=values,confirmation_value=follow,fitted_pairs=top,verified_candidate=winner,
       main_gain=first,cross_panel_gain=subsequent,adopted=adopted,blocked_opening=lost,
       total_perturbation=gains,winner_dose=dose,center=out.tolist(),elapsed_s=perf_counter()-t)
    _write(done,z)
    print('TT584 endgen',g,'adopt',adopted,'winner',winner,'main',first,'confirm',subsequent,
          'actual RMS',gains['rms'],'next scale',sigma_next,'wall',z['elapsed_s'],flush=True)
    return z


def panel(cases,rows,roles):
    def shape(cases,rows):
        a={}
        for r in roles:
            z=[v[r]for v in rows]
            scores=[v['score']for v in z]
            a[r]=dict(scores=scores,total=sum(scores),median=median(scores),zeros=sum(s==0 for s in scores),
                paid_open=sum(v['opening']is True for v in z),playable=sum(v['opening']is not None for v in z),
                at_least_2=sum(s>=2 for s in scores),at_least_5=sum(s>=5 for s in scores),powered=sum(v['powered']for v in z),
                wins=sum(v['wins']for v in z),censored=sum(not v['complete']for v in z),no_feeds=sum(v['no_feeds']for v in z),
                applied=applied(rows,[r]))
        return a
    return dict(overall=shape(cases,rows),by_width={w:shape([c for c in cases if c['width']==w],
        [r for c,r in zip(cases,rows,strict=True)if c['width']==w])for w in WIDTHS},rows=rows,
        better=sum(z['trained']['score']>z['stock']['score']for z in rows),
        worse=sum(z['trained']['score']<z['stock']['score']for z in rows))


def drive(cores):
    p=seal();t=perf_counter()
    basis=M.MotorBasis(M.setup())
    ctx=mp.get_context('spawn')
    with (ROOT/'run.lock').open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=len(cores),mp_context=ctx,initializer=init,initargs=(cores,ctx.Value('i',0)))as executor:
            parity(executor,p)
            theta=np.zeros(M.DIM);sigma=SIGMA;course=[]
            for g in range(GENERATIONS):
                z=step(basis,p,executor,g,theta,sigma);course.append(z)
                theta=np.asarray(z['center']);sigma=z['next_sigma']
            endpoint=dict(protocol=_hash(PLAN),theta=theta.tolist(),theta_sha256=theta_hash(theta),
                          admitted=[i for i,z in enumerate(course)if z['adopted']],
                          center_rms=basis.rms(theta))
            _write(FINAL,endpoint)
            exam={}
            if endpoint['admitted']and np.any(theta):
                for k,cases in p['exams'].items():
                    r=pool_roll(executor,f'exam-{k}',cases,{'stock':np.zeros(M.DIM),'trained':theta},use_old_stock=True)
                    exam[k]=panel(cases,r,('stock','trained'))
            else:
                exam=None
            training=[s for g in course for stage in ('main','confirmation')for r in g[stage]for s in r.values()]
            real=[s for s in training if not s.get('reuse')]
            report=dict(endpoint=endpoint,generations=[dict(generation=q['generation'],
                        adoption=q['adopted'],candidate=q['verified_candidate'],deltas=[q['main_gain'],q['cross_panel_gain']],
                        dose=q['winner_dose'],elapsed=q['elapsed_s'])for q in course],exam=exam,
                        training_actual_streaks=len(real),training_cpu_s=sum(s['cpu']for s in real),
                        generation_wall_s=sum(q['elapsed_s']for q in course),latest_driver_wall_s=perf_counter()-t)
            _write(REPORT,report)
            print('TT584 done',endpoint['admitted'],len(real),
                  None if exam is None else {k:v['overall']for k,v in exam.items()},flush=True)


if __name__=='__main__':
    q=argparse.ArgumentParser(__doc__)
    q.add_argument('stage',choices=('seal','run'))
    q.add_argument('--cores',type=int,nargs='+',default=[0,2,3,4])
    a=q.parse_args()
    if a.stage=='seal':
        p=seal();print('TT584 sealed',_hash(PLAN),p['verified_registry_inputs'],
                       [[r['id']for r in q['main']]for q in p['registered']],flush=True)
    else:
        drive(a.cores)
