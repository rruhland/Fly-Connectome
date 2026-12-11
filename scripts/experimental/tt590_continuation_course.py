"""Learn repeatedly from full continuation differences after a genuine earned opening."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import deepcopy
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch

import numpy as np

from . import tt590_postaward_motor as J, tt588_earn_once as E, tt584_population_course as U
from . import tt587_motor_discovery as discovery, tt462_streak_witness as W
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt590_continuation_course')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
SEED=5900431
A=E.A
S=A.S
NULL=np.zeros((J.N,5))
OPEN0=np.zeros(J.M.DIM)
BANK=('zero','plus','minus')
_W=None


def origin(p,c):
    if c['start']=='online':return p['decks']['online'],c['index_of_parent']
    return E.context(_read(E.PLAN),c['start'],c['assignment'])


def arrival_at(path,role,deep):
    z=_read(Path(path))
    if not z['complete']:return None
    q=A.roots(path,role,range(len(z['points'])))
    q=[r for r in q if r['leg']>=1 or z['points'][r['point']]['opening_count']>0]
    if not q:return None
    if deep:
        a=[r for r in q if r['leg']>=4 or z['points'][r['point']]['opening_count']>=4]
        if a:q=a
    first=min(q,key=lambda r:(r['point'],r['leg']))
    if deep:return min(q,key=lambda r:digest_json([SEED,r['id'],r['point'],r['leg']]))
    return first


def archive():
    p=E.check();r=_read(E.REPORT)
    population=[]
    for stage in ('fresh','related'):
        for i,(a,b) in enumerate(zip(p['prior'][stage],r['panels'][stage]['matched'],strict=True)):
            population.append((stage,i,a,b))
    candidates={}
    for width in U.WIDTHS:
        for j,kind in enumerate(('stock','earned')):
            a=[]
            for stage,i,c,b in population:
                if c['width']!=width:continue
                f=b['source'][j]
                z=arrival_at(f,kind,deep=int(digest_json([SEED,c['id']])[:2],16)%3==0)
                if z is None:continue
                a.append(dict(z,start=stage,index_of_parent=i,assignment=c,opening=kind,
                              archive_sha256=_hash(Path(f)),parent=c['id']))
            candidates[width,kind]=a
    picked={k:[]for k in candidates};used=set();received=set()
    # Alternate across roles and widths, so no subject appears twice across different
    # opening regimes. Five strata around reached state retain an ordinary/deep mix.
    for i in range(10):
        for k,a in candidates.items():
            opts=[q for q in a if q['parent']not in used and q['id']not in received]
            if not opts:raise ValueError(f'Need 40 distinct parent/reception pairs, short {k} round {i}')
            if i%3==0:
                deep=[q for q in opts if q['leg']>=4 or q['point']>0]
                if deep:opts=deep
            wanted=min(opts,key=lambda q:digest_json([SEED,i,q['parent'],q['leg']]))
            picked[k].append(wanted);used.add(wanted['parent']);received.add(wanted['id'])
    all_rows=[]
    for i in range(10):
        for a in picked.values():
            all_rows.append(dict(a[i],slot=len(all_rows)))
    return all_rows[:32],all_rows[32:]


def warm_material():
    params=[];paths=[]
    for f in sorted(discovery.ROOT.glob('held-*-warm-*.json.gz')):
        z=_read(f)
        if z['id'] not in (4689,10112)or not z['legal']:continue
        arr=np.asarray(z['law'])
        if not any(np.array_equal(arr,q)for q in params):
            params.append(arr);paths.append(f)
    if len(params)<2:raise ValueError('TT587 did not produce two physically paid independent joint laws')
    return params,paths


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    eligible,verify=archive();prior,paths=warm_material()
    with patch.multiple(U.R,ROOT=ROOT,NEW={'online':24,'fresh':24},SEED=SEED):
        decks,n=U.R.fresh_decks()
    old=E.check()['prior']['retention']
    archive_ids={q['parent']for q in eligible+verify}|{q['id']for q in eligible+verify}
    assert not archive_ids&{q['id']for q in old}
    novel={q['id']for d in decks.values()for q in d['assessment']}|{i for d in decks.values()for i in d['continuation_ids']}
    assert not novel&archive_ids
    files=[Path(__file__),Path(J.__file__),Path(A.__file__),Path(E.__file__),E.PLAN,E.REPORT,
           U.PLAN,U.M.BASIS,U.FINAL,discovery.PLAN,*paths]
    p=dict(schema='tt590-paired-continuation-learning',train=eligible,checkpoint=verify,decks=decks,old=old,
        prior=np.asarray(prior).tolist(),allocation_sources=n,seed=SEED,
        mechanism='Rerun each archived actually reached paid-prefix receive and preserve worker-local native, optical, incumbent and body state for training only. One acquired five-axis physical field variation is applied at this actual receive, paired plus/minus versus current actor. The continuing causal actor takes all subsequent actual responses under the same assigned TT478 stream. Compare post-opening score through official end of full streak, not next-ball proxy. Ridge on actually enacted signed command changes with zero protections learns present visual/body feedback. No prior data, event time, shot ID or opponent call enters joint policy, only already-public legal award to start later motor.',
        lesson='32 rooted fit and eight stage-one physical checkpoint controls. An actual acquired field then drives 24 chronological physically new roll-ins, half after exact ordinary openers and half after TT588 altered but actually paid openers. Every outcome is retained including no eligible later cue. Find physically reached current failures/paid controls, collect another matched continuation bank, fit one incremental update from its own played course. New exam is the final 24 sealed whole streaks and 12 earlier full paid tests with opening held ordinary. No native oracle or alternatives during these games.',
        criterion='Genuine changed commands and fresh participant physical later gains on checkpoint needed to justify independent test. Compare standalone TT553 to first learned field, accumulated field, and optional already-declared altered-opening stress on same launches only if useful. Worse old skill prevents promotion.',
        pins={str(f):_hash(f)for f in files})
    _write(PLAN,p)
    return p


def check():
    z=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in z['pins'].items()):raise ValueError('Sealed continuation inputs changed')
    return z


def init(cores,c):
    global _W
    with c.get_lock():
        i=c.value;c.value+=1
    os.sched_setaffinity(0,{cores[i]})
    S.C.worker([cores[i]])
    _W=(check(),J.M.MotorBasis(J.M.setup()),np.asarray(_read(U.FINAL)['theta']))


def atom(card,shot,i,n,w,opening='stock'):
    p,b,tt584=_W
    return J.point(card,shot,i,n,J.Play(w,tt584 if opening=='earned'else OPEN0,b,n))


def continue_point(d,k,n,total,w):
    q=[]
    while True:
        card,shot=S.match.serve(d,k,n)
        z=atom(card,shot,n,total,w)
        q.append(z)
        cap=z['reason']=='timeout'
        total=total+len(z['counted_times'])if cap else z['closing_count']
        if cap or z['reason']=='arm_fault':return total,q,cap
        n+=1


def branch(c,s,w,probe,d,k):
    a,v=S.M.WORLD[0];wide,rig,stride,lo,hi=v
    s['plant'].restore(a);A.restore_helpers(s['helpers']);a.model.geom_rgba[:]=s['color']
    eye=A.roi.observer(rig,a.control_dt,False,wide)
    eye.base=deepcopy(s['vision'],{id(rig):rig});eye.camera.prior=deepcopy(s['camera'])
    pupil=deepcopy(s['pupil']);motor=J.Motor(w)
    r=s['cut'];x,q,ref,u,prev=(np.asarray(r[k])for k in ('x','q','ref','u','prev'))
    action=[];disabled=False;when=process_time()
    for j in range(a.max_steps-r['t']):
        t=r['t']+j
        if j:
            q=a.joints.copy();_,x,_,_,_=eye.step(t,wide,q)
            u=pupil.command(x,q,ref,stride,lo,hi)
        if x is not None and x[4]>.85:disabled=True
        issued=motor.direct(x,q,ref,stride,lo,hi,u,prev,None if disabled else probe)
        action.append(issued.tolist());prev=q
        _,_,done,cap,_=a.exchange(issued,S.MP.FAR_COMMAND)
        ref=np.clip(ref+stride*issued,lo,hi)
        if done or cap:break
    cpu=process_time()-when
    events=list(a.events);pl=a.point_placements()
    previous=_read(Path(c['origin']))['points'][c['point']]
    st=W.native_stats(events,truncated=bool(cap));z=W.update_count(previous['opening_count'],st)
    target=A.receipts.pair_result(dict(events=events,placements=pl),c['leg'])
    if target is None and not cap:raise ValueError('Chosen true later receipt was not retained')
    if target is not None and target['incoming']!=c['arrival']:raise ValueError('Branches did not play the same reached ball')
    total=z['peak']
    if z['reason']=='arm_fault'or cap:follow=[]
    else:total,follow,cap=continue_point(d,k,c['point']+1,total,w)
    return dict(cut=r,events=events,placements=pl,total=total,actual_suffix=action,following=follow,
        score=st,terminal=z['reason'],cap=bool(cap),target=target,physical_delta=motor.probe_rows,motor=motor.audit(),
        point_cpu_s=cpu+sum(x['point_cpu_s']for x in follow))


def source_root(c):
    if _hash(Path(c['origin']))!=c['archive_sha256']:
        raise ValueError('Already reached practice source changed')
    original=_read(Path(c['origin']))
    q=original['points'][c['point']]
    return original,q


def continuous_pay(s):
    return .25*min(14,max(0,s-1))+1.60*(s>=3)+2.20*(s>=5)+2.40*(s>=10)+3.0*(s>=30)


def probe(p,c,which):
    rng=np.random.default_rng([SEED,which,c['slot'],c['id']])
    if c['slot']%3!=2:return .64*np.asarray(p['prior'][c['slot']%len(p['prior'])])
    return .51*np.asarray(discovery.proposals(rng,2)[0])


def physical_bank(job):
    stage,c,w,test=job;p,_,_=_W
    d,k=origin(p,c)
    original,q=source_root(c)
    modes=('zero','trial')if test is not None else BANK
    fns={kind:ROOT/f'{stage}-{c["slot"]:02d}-{kind}.json.gz'for kind in modes}
    if all(f.exists()for f in fns.values()):
        return [dict(role=kind,path=str(f),case=c)for kind,f in fns.items()]
    out=[]
    with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
        s=A.snapshot(c)
        if s is None:
            f=ROOT/f'{stage}-{c["slot"]:02d}-unresolved.json'
            _write(f,dict(case=c,reason='No phase-zero public view in enrolled later receipt',protocol=_hash(PLAN)))
            return []
        b=probe(p,c,0 if stage=='pass1'else 1)
        for kind,f in fns.items():
            if not f.exists():
                v=branch(c,s,test if kind=='trial'else w,b if kind=='plus'else -b if kind=='minus'else None,d,k)
                if kind=='zero':
                    clocks=s['cut']['t']
                    exact=(q['actions'][clocks:]==v['actual_suffix'] and
                         digest_json(q['events'])==digest_json(v['events'])and
                         digest_json(q['placements'])==digest_json(v['placements'])and original['returns']==v['total'])
                    if not exact:raise ValueError(f'No-op continuation differs from original tape: {stage} {c["id"]}')
                    v['exact_archived_zero']=True
                v.update(protocol=_hash(PLAN),mode=kind,id=c['id'],parent=c['parent'],stage=stage,
                         initial_w_sha=digest_json(w),probe_plus=b.tolist())
                _write(f,v)
            out.append(dict(role=kind,path=str(f),case=c))
    return out


def actual_game(job):
    stage,i,role,c,w,opening=job;p,_,_=_W
    if stage=='old':
        d,k=E.context(_read(E.PLAN),'retention',c)
    else:d,k=p['decks'][stage],i
    if stage=='old'and role=='stock':
        f=Path(c['stocks']['tape'])
        if _hash(f)!=c['stocks']['sha256']:raise ValueError('Older exact retained tape changed')
        return dict(T=dict(U.summarize(_read(f)),id=c['id']),path=str(f),i=i,role=role)
    f=ROOT/f'{stage}-{i:02d}-{role}.json.gz'
    key=dict(protocol=_hash(PLAN),stage=stage,i=i,role=role,law=digest_json(w),opening=opening)
    z=_read(f)if f.exists()else dict(**key,points=[],complete=False,returns=0)
    if any(z[k0]!=v for k0,v in key.items()):raise ValueError('Resume selector changed')
    E.verify(z,d,k)
    while not(z['complete']or z.get('native_censored')):
        n=len(z['points']);card,shot=S.match.serve(d,k,n)
        q=atom(card,shot,n,z['returns'],w,opening)
        z['points'].append(q);z['complete']=q['reason']=='arm_fault'
        if q['reason']=='timeout':z['native_censored']=True;z['returns']+=len(q['counted_times'])
        else:z['returns']=q['closing_count']
        E.verify(z,d,k);_write(f,z)
    return dict(T=dict(U.summarize(z),id=c['id']),path=str(f),i=i,role=role)


def calibration(ex,stage,cases,w,test=None):
    tasks=[ex.submit(physical_bank,(stage,c,np.asarray(w).tolist(),None if test is None else np.asarray(test).tolist()))for c in cases]
    results=[]
    for f in as_completed(tasks):
        a=f.result()
        if a:
            c=a[0]['case']
            vals=[(_read(Path(q['path']))['total'],_read(Path(q['path']))['motor']['material'])for q in a]
            print('TT590 full suffix',stage,c['slot'],c['id'],c['opening'],c['leg']+1,vals,flush=True)
            results.append(a)
    return sorted(results,key=lambda a:a[0]['case']['slot'])


def fitting(p,rows,w,f):
    if f.exists():return _read(f)
    obs=[];labs=[];weight=[];records=[]
    for arms in rows:
        a={v['role']:_read(Path(v['path']))for v in arms}
        c=arms[0]['case']
        if any(z['cap']or z['target'] is None for z in a.values()):continue
        z=a['zero'];b=max((a[k]for k in ('plus','minus')),key=lambda x:continuous_pay(x['total']))
        advantage=continuous_pay(b['total'])-continuous_pay(z['total'])
        # A still-early failure is not converted into imitation data. Both reachable
        # paired signs and their genuine wins or failures are kept in the evidence.
        material=sum(float(max(abs(np.asarray(q['delta']))))>=.025 for q in b['physical_delta'])
        usable=advantage>.07 and material>=4
        if usable:
            use=b['physical_delta'];label_scale=min(1.,advantage/2.8)
            source_weight=1.0
        else:
            use=b['physical_delta'];label_scale=0.
            source_weight=.95 if z['total']>=5 or z['target']['legal']else .36
        for v in use:
            obs.append(v['x'])
            labs.append(np.asarray(v['delta'])*label_scale/max(.25,v['h']))
            weight.append(source_weight/max(1,len(use)))
        records.append(dict(id=c['id'],parent=c['parent'],base=z['total'],best=b['total'],advantage=advantage,
                            usable=usable,material=material,
                            actual_first_paid=[z['target']['legal'],b['target']['legal']],each={k:q['total']for k,q in a.items()}))
    x=np.asarray(obs);y=np.asarray(labs);r=np.asarray(weight)
    n=sum(z['usable'] for z in records)
    if not len(x):delta=NULL
    else:delta=np.linalg.solve(x.T@(x*r[:,None])+1.8*np.eye(J.N),x.T@(y*r[:,None]))
    energy=float(np.sqrt(np.mean((x@delta)**2)))if len(x)else 0.
    scale=min(1.,.105/max(energy,1.e-9));new=np.asarray(w)+scale*delta
    a=dict(protocol=_hash(PLAN),enrollment=len(rows),model=new.tolist(),previous=np.asarray(w).tolist(),
        change_rms=min(.105,energy),prior_root_positive=n,training=records,trained_examples=len(x))
    _write(f,a)
    print('TT590 fit',str(f),len(records),'positive',n,'model train context RMS',a['change_rms'],flush=True)
    return a


def games(ex,p,stage,roles):
    cases=p['old']if stage=='old'else p['decks'][stage]['assessment']
    tasks=[]
    for i,c in enumerate(cases):
        for role,w,opening in roles(i):
            tasks.append(ex.submit(actual_game,(stage,i,role,c,np.asarray(w).tolist(),opening)))
    out={}
    for f in as_completed(tasks):
        v=f.result()
        out.setdefault(v['i'],dict())[v['role']]=v
        print('TT590 actual',stage,v['i'],v['role'],v['T']['id'],v['T']['score'],v['T']['opening'],
              v['T']['material'],flush=True)
    return [out[i]for i in sorted(out)]


def prepare_online(p,rows):
    a=[]
    for i,line in enumerate(rows):
        f=Path(line['roll-in']['path'])
        mode='earned'if (i//2)%2 else 'stock'
        c=arrival_at(f,mode,deep=(i//4)%2==1)
        if c is None:continue
        parent=p['decks']['online']['assessment'][i]['id']
        if any(c['id']==x['id']for x in a):continue
        a.append(dict(c,slot=i,start='online',index_of_parent=i,parent=parent,opening=mode,archive_sha256=_hash(f)))
    _write(ROOT/'online-reached.json',dict(rows=a,assigned=24,dropped_as_no_reached_root=24-len(a),protocol=_hash(PLAN)))
    return a


def score_checkpoint(out):
    v=[]
    for a in out:
        q={v['role']:_read(Path(v['path']))for v in a}
        v.append(dict(id=a[0]['case']['id'],score=[q[k]['total']for k in ('zero','trial')],
                      material=q['trial']['motor']['material']))
    gained=sum(x['score'][1]>x['score'][0]for x in v);lost=sum(x['score'][1]<x['score'][0]for x in v)
    mean=float(np.mean([continuous_pay(x['score'][1])-continuous_pay(x['score'][0])for x in v]))if v else 0.
    return dict(rows=v,gained=gained,lost=lost,delta=mean,qualified=gained>=2 and mean>-.35)


def panel(p,stage,rows):
    cases=p['old']if stage=='old'else [dict(width=x['exposure'])for x in p['decks'][stage]['assessment']]
    data={}
    for name in ('first','trained','stress'):
        if name not in rows[0]:continue
        base='stress-stock' if name=='stress'else 'stock'
        a=[dict(stock=r[base]['T'],trained=r[name]['T'])for r in rows]
        data[name]=U.panel(cases,a,('stock','trained'))
        passed=0
        for pair in rows:
            x,y=[_read(Path(pair[k]['path']))for k in (base,name)]
            for u,v in zip(x['points'],y['points']):
                rr=v['motor']['release']
                stop=rr+1 if rr is not None else len(v['actions'])
                if u['card']!=v['card']or u['shot']!=v['shot']or u['actions'][:stop]!=v['actions'][:stop]:
                    raise ValueError('A post-award comparison changed the matched opening')
                if rr is not None:break
            passed+=1
        data[name]['exact_opening_signed_prefix']=passed
    return dict(evaluation=data,tapes=rows)


def driver(cores):
    p=seal();ctx=mp.get_context('spawn');at=perf_counter()
    with (ROOT/'run.lock').open('w')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=len(cores),mp_context=ctx,initializer=init,
                initargs=(cores,ctx.Value('i',0)))as ex:
            a=calibration(ex,'pass1',p['train'],NULL)
            m=fitting(p,a,NULL,ROOT/'first-weights.json')
            q=calibration(ex,'checkpoint1',p['checkpoint'],NULL,m['model'])if m['prior_root_positive']>=4 else []
            initial=score_checkpoint(q)
            _write(ROOT/'first-checkpoint.json',dict(protocol=_hash(PLAN),**initial))
            print('TT590 first native checkpoint',initial,flush=True)
            result=dict(protocol=_hash(PLAN),initial_checkpoint=initial,online_roots=0,independent=None)
            if initial['qualified']:
                w=np.asarray(m['model'])
                roll=games(ex,p,'online',lambda i:[('roll-in',w,'earned'if (i//2)%2 else 'stock')])
                act=prepare_online(p,roll)
                acquired=calibration(ex,'pass2',act,w)
                n=fitting(p,acquired,w,ROOT/'final-weights.json')
                final=score_checkpoint(calibration(ex,'checkpoint2',p['checkpoint'],NULL,n['model']))
                result.update(online_roots=len(act),final_checkpoint=final,online_play=roll)
                if n['prior_root_positive']>=3 and final['qualified']:
                    now=n['model']
                    fresh=games(ex,p,'fresh',lambda _:[('stock',NULL,'stock'),('first',w,'stock'),
                       ('trained',now,'stock'),('stress-stock',NULL,'earned'),('stress',now,'earned')])
                    old=games(ex,p,'old',lambda _:[('stock',NULL,'stock'),('first',w,'stock'),('trained',now,'stock')])
                    result['independent']=dict(fresh=panel(p,'fresh',fresh),old=panel(p,'old',old))
            result['total_elapsed_s']=perf_counter()-at
            _write(RESULT,result);print('TT590 complete',result['online_roots'],bool(result['independent']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('phase',choices=('seal','run'))
    p.add_argument('--cores',nargs='+',type=int,default=[0,2,3,4]);a=p.parse_args()
    if a.phase=='seal':
        q=seal();print('TT590 sealed',_hash(PLAN),len(q['train']),len(q['checkpoint']),flush=True)
    else:driver(a.cores)
