"""Reuse actually earned joint-reference motion on known real training receives."""
from argparse import ArgumentParser
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter, process_time

import numpy as np

from . import (tt340_middle_low_practice as source, tt341_headless_prefix as head,
               tt326_supported_left_course as t, tt339_achieved_inverse as motor)
from .tt19_view_full_game import digest_json
from .tt37_optical_clinic import OpticalClinic
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt346_earned_motion_family')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
DT=1/60.
POS=(6723,1)
HELD=((12055,17),(5766,5))
SCALE=np.array([.20,.15,.12,.8,1.15,1.15])


def data(role,i):
    path=source.ROOT/'public'/role/f'{i}.json.gz'
    raw=_read(path);doc=_read(source.tape(role))
    r=next(r for r in doc['rows'] if r['shot']['id']==i)
    if raw['physical_command_sha256']!=digest_json(r['actions']) or r['tt340_public']['sha256']!=_hash(path):
        raise ValueError('Unverified live proprioception/camera/control synchronization')
    return raw,r,doc,path


def intervals(raw):
    scored=raw['official_legal_scores']
    k_far=0
    out=[]
    for j,(side,stamp) in enumerate(scored):
        if side!=-1:continue
        paid=j+1<len(scored) and scored[j+1][0]==1
        answered=paid and j+2<len(scored) and scored[j+2][0]==-1
        stop=scored[j+1][1] if paid else len(raw['controls'])*DT
        obs=[(i,x) for i,x,*_ in raw['controls'] if x is not None and i%2==0 and stamp<=i*DT<stop]
        starts=[(i,x) for i,x in obs if -1.18<x[1]<-.70 and x[4]<-1.1]
        reversals=[(i,x,k,y) for (i,x),(k,y) in zip(obs,obs[1:]) if 0<k-i<=8 and x[1]<-.8 and x[4]<-.75<.75<y[4]]
        if starts:
            g,x=starts[0]
            end=reversals[0][2] if len(reversals)==1 else None
            valid=bool(answered and end is not None and g+7<=end<=g+34)
            out.append(dict(leg=k_far,gate=g,cue=x,paid_and_answered=answered,clip_support=valid,observed_exit=end))
        k_far+=1
    return out


def rank(a,b):
    return float(np.linalg.norm((np.array(a)-b)/SCALE))


def entry(v,role,i,pin):
    raw,r,doc,f=data(role,i);pin.update((f,source.tape(role)))
    offer=next(o for o in r['placements']['delivered'] if o['leg']==v['leg'])
    if bool(offer['near_landed'])!=v['paid_and_answered']:
        raise ValueError('Publicly anchored pay/answer differs from the engineering receipt')
    return {**v,'id':i,'role':role,'incoming':t.arrival(r['events'],offer),'source_tape':str(source.tape(role))}


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Changed sealed TT346 physical trial')
        return p
    p340=source.checked()
    pin={source.PLAN,Path(__file__),Path(head.__file__),Path(t.old.driver.__file__),
         Path(t.old.driver.__file__).with_name('tt316_exact_far_drive.cpp'),source.GAME.COURSE.OPTIC,
         t.OP.ATLAS,t.OP.ROUTES}
    cohort=_read(source.ROOT/'practice-results.json'); pin.add(source.ROOT/'practice-results.json')
    pool=[]
    for c in p340['layouts']['practice']['cards']:
        i=c['id'];raw,_,_,f=data('mixed-live',i);pin.add(f)
        if i==POS[0]:continue
        for v in intervals(raw):
            if v['clip_support'] and abs(v['cue'][0])<=.34 and v['cue'][2]<1.085:
                pool.append({**v,'role':'mixed-live','id':i})
    if len({v['id'] for v in pool})<3:raise ValueError('Insufficient independent public earned body clips')
    raw,_,_,_=data('mixed-live',POS[0])
    pos=entry(next(v for v in intervals(raw) if v['leg']==POS[1] and v['clip_support']),'mixed-live',POS[0],pin)
    eligible=[]
    for q in cohort['modes']['ordinary-live']['rows']:
        i=q['id'];raw,_,_,f=data('ordinary-live',i);p=intervals(raw);pin.add(f)
        for o in q['offers']:
            if not o['strict_fully_observed_low'] or o['typed']!='untouched':
                continue
            cue=next((v for v in p if v['leg']==o['leg']),None)
            if cue is None:continue
            options=[v for v in pool if v['id']!=i]
            donor=min(options,key=lambda v:(rank(v['cue'],cue['cue']),v['id'],v['gate']))
            eligible.append(dict(target=entry(cue,'ordinary-live',i,pin),donor=donor,distance=rank(donor['cue'],cue['cue'])))
    if not eligible:raise ValueError('No genuine public phase with independent donor')
    pick=min(eligible,key=lambda v:(v['distance'],v['target']['id']))
    pin.add(source.tape('mixed-live'))
    p=dict(pins={str(f):_hash(f) for f in sorted(pin)},positive=pos,development=pick,
           other_real_misses=eligible,public_earned_clips=pool,reserved_untouched=HELD,
           teach='Only public observed optical inward->outward sign change bounded by own legal reward plus '
                 'genuine subsequent far reward. Start at the first scene-consistent inbound depth cue after public '
                 'far score. Use actually issued reference movement, not estimated native touch clock or paddle pose.',
           comparison='Review known positive first. Exact physical original prefix in headless worker, then '
                      'original signed suffix and one small deliberate achieved-shape time change (factor .97). '
                      'Only if the altered positive still earns with a far answer, open the selected earlier genuine '
                      'untouched TT340 ordinary receipt. Try one independently earned nearest public clip twice: '
                      'public pace-aligned relative reference transport, and same family with a bounded 40% start '
                      'pose alignment. Read nominal validity separately; never require it to physically issue. '
                      'Budget three total deliberately changed branches, plus frozen recorded-control reissues. No held.',
           major_gate='If the positive itself cannot survive slight temporal variation, stop before the miss. Else '
                      'a new actual own legal target and actual powered answer on the same deficit arrangement '
                      'is a feasibility witness only. Keep all originally failed/no-feed trajectories; no dose tuning.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT346 earned',len(pool),'from',len({x['id'] for x in pool}), 'pick',
          (pick['target']['id'],pick['target']['leg']), 'donor',(pick['donor']['id'],pick['donor']['leg']),
          'distance',pick['distance'],flush=True)
    return p


def paths(v,w,kind,stride,lim):
    u,_,_,_=data(v['role'],v['id']); dr,_,_,_=data(w['role'],w['id'])
    r=np.asarray([x[4] for x in dr['controls'][w['gate']:w['observed_exit']+6]],float)
    initial=np.asarray(u['controls'][v['gate']][4])
    if kind=='base':
        targets=np.asarray([x[4] for x in u['controls'][v['gate']+1:v['gate']+len(r)]])
        return np.ascontiguousarray(targets),1.0
    eta=lambda x:(-1.49-x[1])/x[4]
    pace=.97 if kind=='small_earned_retime' else float(np.clip(eta(v['cue'])/eta(w['cue']),.84,1.17))
    q=np.arange(1,int(np.ceil((len(r)-1)*pace))+1)
    ray=np.asarray([[np.interp(k/pace,np.arange(len(r)),r[:,j]) for j in range(6)] for k in q])
    out=initial + ray-r[0]
    if kind=='pose_pace':
        out+=np.minimum(1.,q[:,None]/7.)*.4*np.clip(r[0]-initial,-.15,.15)
    out[:,5]=initial[5]
    return np.clip(out,*lim),pace


def nominal(v,req,raw,doc):
    gate=v['gate']; clock=gate*DT;x=np.array(raw['controls'][gate][1]);start=process_time()
    with t.old.centered(doc['ready']):
        model=OpticalClinic(body=True)
        try:
            for k,_,q,__,r in raw['controls'][:gate+1]:
                model.propagate(k,np.asarray(q),np.asarray(r))
            class CurrentPublic:
                bounced=True
                time=clock
                def advance(self,t):return x[:3].copy(),x[3:].copy()
            model.latest=CurrentPublic();model.tick=gate;model.tracker=SimpleNamespace(filter=None)
            model.previous=np.asarray(raw['controls'][gate][2])
            model.rate=(model.previous-np.asarray(raw['controls'][gate-1][2]))/DT
            model.reference=np.asarray(raw['controls'][gate][4]);model.bounced=True;model.sync()
            path=np.ascontiguousarray([np.vstack((req,np.tile(req[-1],(55,1))))])
            feedback=np.zeros((1,9))
            _,y=model.predict.trajectories(path,source.GAME.MP.AIM,len(req)*DT,feedback=feedback)
            return dict(public_only=True,zero_spin_assumption=True,model_contact=bool(feedback[0,1]>0),
                        predicted_legal=bool(np.isfinite(y[0,0])),feedback=[float(x) if np.isfinite(x) else None for x in feedback[0]],
                        simulated_cost=float(y[0,0]) if np.isfinite(y[0,0]) else None,cpu_s=process_time()-start)
        finally:model.twin.close()


def actual(a,v,kind,targets,raw,stride,lim):
    i,j=v['gate'],v['leg'];reference=np.asarray(raw['controls'][i][4]);issued=[];log=[]
    for h in range(a.max_steps-i):
        q=a.joints.copy()
        if kind=='base':
            if i+h>=len(raw['controls']):break
            u=np.asarray(raw['controls'][i+h][3])
        else:
            u=(np.clip((targets[h]-reference)/stride,-.8,.8) if h<len(targets) else np.zeros(6))
        reference=np.clip(reference+u*stride,*lim)
        _,_,done,trunc,_=a.exchange(u,np.zeros(5));issued.append(u.tolist());log.append(q.tolist())
        z=t.audit(a.events,opening_side=1)
        if done or trunc or z['returns']>=2*j+3:break
    p=a.point_placements();o={q['leg']:q for q in p['delivered']};offer=o.get(j)
    z=t.audit(a.events,opening_side=1)
    original=[q[3] for q in raw['controls'][i:i+len(issued)]]
    delta=np.asarray(issued[:len(original)])-np.asarray(original)
    return dict(kind=kind,actual_score=[z['learner'],z['opponent']],events=a.events,placements=p,
                incoming=t.arrival(a.events,offer) if offer else None,paid=bool(offer and offer['near_landed']),
                matched=bool(offer and t.arrival(a.events,offer)==v['incoming']),touch=offer and offer['near_contact'],
                true_powered_answer=bool(offer and offer['near_landed'] and j+1 in o),
                missing_eligible_far=bool(j not in o and j-1 in o and o[j-1]['near_landed']),
                failure_to_answer_paid=bool(j in o and o[j]['near_landed'] and j+1 not in o),
                changed_exact_frames=int(np.sum(np.max(abs(delta),axis=1)>1.e-8)),
                controls=issued,encoder_positions=log,elapsed_s=float(a.data.time))


def paired(v,w,kinds):
    raw,r,doc,_=data(v['role'],v['id']); i=v['gate']
    law=source.supply.teacher(source.composite) if v['role']=='mixed-live' else nullcontext()
    start=process_time();wall=perf_counter()
    with law,t.old.centered(doc['ready']),t.old.driver.enabled(),closing(t.OP.arena()) as a:
        a.launch(r['shot'],card=raw['card']);a.partner.reset(seed=raw['card']['seed'])
        stride,lim=motor.exact_controls(a)
        for row in raw['controls'][:i]:a.exchange(np.asarray(row[3]),np.zeros(5))
        head.check_worker(a)
        if not np.allclose(a.joints,raw['controls'][i][2],atol=1e-10,rtol=0):
            raise ValueError('Original actual public encoder state changed')
        h=dig=digest_json(a.events),head.state(a)
        expected=[e for e in r['events'] if e['time']<=i*DT+1e-8]
        if digest_json(expected)!=dig[0]:
            raise ValueError('Original actual referee history changed by the physical prefix')
        out=[]
        for kind in kinds:
            req,pace=paths(v,w,kind,stride,lim)
            forecast=nominal(v,req,raw,doc)
            q,cost=head.serial_child(actual,a,v,kind,req,raw,stride,lim)
            if h!=(digest_json(a.events),head.state(a)):
                raise ValueError('A changed physical branch mutated the original attained prefix')
            if kind=='base':
                n=i+len(q['controls']);want=[e for e in r['events'] if e['time']<=n*DT+1e-8]
                if not q['matched'] or digest_json(q['events'])!=digest_json(want):
                    raise ValueError('Frozen exact source action replay failed')
            out.append(dict(phase_scale=pace,causal_public_snapshot=v['cue'],nominal=forecast,child_cpu=cost,**q))
            print('TT346',v['id'],v['leg'],kind,q['matched'],q['changed_exact_frames'],q['touch'] is not None,
                   q['paid'],q['true_powered_answer'],forecast['predicted_legal'],flush=True)
    return dict(case=v,donor=w,rows=out,cpu_s=process_time()-start+
                sum(q['child_cpu']['user_s']+q['child_cpu']['system_s'] for q in out),wall_s=perf_counter()-wall)


def run():
    head.check_worker()
    p=seal(); control=paired(p['positive'],p['positive'],('base','small_earned_retime'))
    preserved=control['rows'][1]
    ok=bool(preserved['matched'] and preserved['changed_exact_frames']>=2 and preserved['paid'] and preserved['true_powered_answer'])
    out=dict(protocol=_hash(PLAN),positive=control,opens_known_deficit=ok,complete=not ok)
    _write(RESULT,out)
    if ok:
        x=p['development'];out['known_deficit']=paired(x['target'],x['donor'],('base','pace','pose_pace'))
    _write(RESULT,dict(**{k:v for k,v in out.items() if k!='complete'},complete=True))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','run'));k=a.parse_args().stage
    seal() if k=='seal' else run()
