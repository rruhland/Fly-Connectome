"""Give one otherwise rejected ordinary joint path access to the actual arm."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt124_contact_curriculum as common
from . import tt146_ensemble_verifier as verify
from . import tt134_teacher_state as rates_kernel
from .tt75_dense_fit import DenseFlight
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt149_disagreement_admission')
PLAN, OUT = ROOT / 'protocol.json', ROOT / 'forks.json.gz'
AMBIGUITY_PLAN, AMBIGUITY = ROOT / 'ambiguity.protocol.json', ROOT / 'ambiguity.json.gz'
SOURCE = Path('artifacts/tt75/forward-only/fresh-dense.json.gz')
BASE_BANK = common.season.CARRY
PARAM = verify.settings_source
HORIZON=common.school.H
TABLE_PHASE=.65
BUDGET=28
HYPOTHESIS = 'horizontal-only'
mpc, school, course = common.mpc, common.school, common.course


def candidates_for(row, offer):
    far, bounce, line = (offer.get(k) for k in ('far_contact','near_bounce','receive_line'))
    if not (far and bounce and line and offer.get('near_contact')):
        return []
    end=offer['near_contact']['step']
    d = row['forward_observer']['decisions']
    detected=[]
    for s in row['searches']:
        tick=s['tick']
        if not (far['step'] + 3 < tick < end-6 and bounce['time'] < tick*mpc.DT):
            continue
        n=d[tick]; old,new=n['prior'],n['belief']
        if n['tick']!=tick or n['forward_source']!='upgraded' or old is None or new is None:
            continue
        if not (-1.24<old[1]<-.50 and old[5]>TABLE_PHASE and old[4]<-1.):
            continue
        if verify.fusion.compatibility(np.asarray(old),np.asarray(new))!='joint_inbound':
            continue
        detected.append((tick,s,n))
    return detected


def seal():
    doc=_read(SOURCE)
    if len(doc['rows'])!=32 or doc['carry_sha256']!=_hash(BASE_BANK):
        raise ValueError('The passive evidence or its original frozen actor did not come from the fixed course')
    miss=[]; controls=[]
    excluded={3431,5530,6500,7776} | {c['id'] for c in doc['cards'][:8]}
    for i,(c,r) in enumerate(zip(doc['cards'],doc['rows'],strict=True)):
        if c['id'] in excluded:
            continue
        offers=r['placements']['delivered']
        if not offers:
            continue
        for o in ([offers[-1]] if not offers[-1]['near_landed'] else []) + offers[:1]:
            possible=candidates_for(r,o)
            if not possible:
                continue
            tick,_,signal=possible[0]
            leaf=dict(i=i,id=c['id'],tick=tick,leg=o['leg'],paid=o['near_landed'],receive_line=o['receive_line']['xyz'],
                      projected_height_m=school.projected_height(o['receive_line']),incoming_y_mps=o['receive_line']['velocity'][1],
                      original_game_own=r['score']['learner'],cached_key=school.digest_json(signal))
            if o['near_landed']:
                controls.append(leaf)
            elif not miss or miss[-1]['id']!=c['id']:
                miss.append(leaf)
    if len(miss)<5:
        raise ValueError('Not enough independent physically touchable contexts')
    ids={c['id'] for c in miss}
    routine=[c for c in controls if c['id'] not in ids][:2]
    if len(routine)!=2:
        raise ValueError('Need fixed routine protection witnesses')
    sources = (SOURCE,BASE_BANK,BASE_BANK.with_suffix('').with_suffix('.npz'),mpc.BANK,course.PRACTICE,course.OPTIC,
               common.season.fresh.RISK,PARAM,rates_kernel.CPP,Path(verify.fusion.__file__))
    p=dict(schema='tt149-real-disagreement-admission-1',sources={str(f):_hash(f) for f in sources},
           practice=miss[:-2],assessment=miss[-2:],controls=routine,source_exclusions=sorted(excluded),
           budget=BUDGET,logical_verification=2*3*(BUDGET+1),phase_vertical_speed_mps=TABLE_PHASE,
           statement='Take actual physical advances from the cached TT75 later24 course only, outside separate 3431/5530 witnesses and camera calibration. Both camera estimates are causally recomputed or locked before the old search clock. At that attained state run one fresh ordinary 28-path direct search with its original nominal observations and frozen prior. Hold all issued commands fixed between forward beliefs. A stable ordinary incumbent preserves the exact factual tape. Otherwise only a nominally illegal ordinary proposal that becomes legal in the fixed horizontal belief and one associated jitter may be tried once on the actual shared offer. The matched independent choice picks the lowest original proxy loss among the same nominal rejections with physical modeled separation and no horizontal input to choice. Candidate count and actuator constraints are shared.',
           gate='The routine case and outcome labels are available only to the evaluator. First test the frozen naturally missed practice and routine contexts. At least two distinct no-payload nominal misses must be physically rescued and answered by the admission choice but not the alternate legacy-ranked choice, with no scored routine lost. The additional assessment releases and any proposal-class endorsement remain locked unless this holds. No actor sees source release labels or archived future controls. Source suffixes are evaluator-only, and single incoming branches are not milestones or games.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Changed shot split or fixed comparison')
    _write(PLAN,p)
    print('practice', [r['id'] for r in p['practice']],'controls', [r['id'] for r in routine],
          'locked test', [r['id'] for r in p['assessment']],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['sources'].items()):
        raise ValueError('Locked ordinary physics or public readings changed')
    return p


def recover(actor,r,case,settings):
    fit=DenseFlight(1/120,settings)
    h=r['forward_observer']; t=case['tick']; samples=h['public_points']; index=0; current=None
    for j,n in enumerate(h['decisions'][:t+1]):
        now=j*mpc.DT
        if n['tick']!=j:
            raise ValueError('Off-clock public snapshot')
        while index<len(samples) and samples[index]['time']<=now+1e-8:
            earlier=samples[index]; index+=1
            fit.ingest(earlier['time'], None if earlier['point'] is None else np.asarray(earlier['point']))
        old=None if n['prior'] is None else np.asarray(n['prior'])
        q,ref=np.asarray(n['encoders']),np.asarray(n['reference'])
        current=None if old is None else verify.fusion.Current(now,old,bool(old[5]>TABLE_PHASE and old[4]<-.9))
        actor.engine.observe(j,SimpleNamespace(latest=None) if current is None else verify.fusion.Tracker(current,None),q,ref)
    if school.digest_json(n)!=case['cached_key'] or n['forward_source']!='upgraded' or not actor.engine.sync():
        raise ValueError('Locked causal public snapshot missing')
    result=fit.fit(now)
    if result is None:
        return None, 'no independent public fit'
    (new,spin),dense=result
    if dense.time>now+1e-8 or not np.allclose(new,n['belief'],atol=1e-11,rtol=0.):
        raise ValueError('Retained public RGB samples did not reconstruct the original causal dense vector')
    nominal=np.r_[actor.engine.twin.ball.copy(),actor.engine.twin.velocity.copy()]
    separate,reason=verify.condition(nominal,new,bool(actor.engine.twin._received_bounce),bool(dense.bounce is not None))
    if HYPOTHESIS not in separate:
        return None, reason
    return dict(old=nominal,new=separate[HYPOTHESIS],measured=np.asarray(new),note=n,q=q,ref=ref,
                causal_images=index,spin_not_used=np.asarray(spin).tolist()), 'same-clock public contrast'


def rate_path(goals,ref,stride,lo,hi):
    previous=ref.copy(); commands=[]
    for desired in mpc.tail(np.asarray(goals),HORIZON):
        u=np.clip((np.clip(desired,lo,hi)-previous)/stride,-.8,.8)
        commands.append(u.copy())
        previous=np.clip(previous+stride*u,lo,hi)
    return np.asarray(commands)


def generate(actor,x,q,ref,limits,t):
    base=actor.priors.home.copy()
    target,conf=actor.raw.get(x,q)
    if target is not None:
        base+=conf*(target-base)
    calls=[]
    normal=actor.trial

    def capture(goals, *, long=False, traces=False):
        if not long and not traces:
            calls.append(np.array(goals,copy=True))
        return normal(goals,long=long,traces=traces)

    with patch.object(actor,'trial',capture):
        actor.search(t,x,q,ref,base)
    if not calls or len(calls[0])!=BUDGET:
        raise ValueError('Ordinary primary path budget changed')
    ordinary=actor.best if actor.best is not None else np.broadcast_to(base,(mpc.HORIZON,6))
    return [rate_path(p,ref,*limits) for p in [ordinary,*calls[0]]],actor.notes[-1]


def admit(old,new,paths):
    if old[0]['legal'] and old[0]['votes'] and new[0]['legal'] and new[0]['votes']:
        return {},'supported original incumbent'
    rejected=[i for i in range(1,len(paths)) if not old[i]['legal'] and not np.array_equal(paths[i],paths[0])]
    supported=[i for i in rejected if new[i]['legal'] and new[i]['votes']]
    if not supported:
        return {},'no corroborated nominal rejection'
    admitted=min(supported,key=lambda i:new[i]['score'])
    ordinary=[i for i in rejected if old[i]['separation']]
    if not ordinary:
        return {},'no comparable legacy-ranked rejected motion'
    blind=min(ordinary,key=lambda i:old[i]['score'])
    return dict(ordinary=0,legacy_ranked_reject=blind,horizontal_admission=admitted),'paired real permission'


def exchange(a,state,card,row,case,paths,issued,guard,*,max_ticks=104):
    grades={}; prior={}
    for name,k in issued.items():
        signature=verify.signature(paths[k]);
        if signature in prior:
            grades[name]=prior[signature]
            continue
        taped=np.vstack((paths[k],np.zeros((max_ticks-HORIZON,6))))
        grade=school.physical(a,state,card,row,case,taped,guard)
        if grade.get('unmatched') or grade['clearance']['penetration_samples']:
            raise ValueError('Admission path differs from original physical local offer or CAD support')
        grades[name]=grade
        prior[signature]=grade
    return grades


def summarize(rows):
    c=Counter()
    for row in rows:
        scene=row['case']; grades=row.get('branches',{})
        c['scenes']+=1
        c['licensed']+=bool(grades)
        c['routine_controls']+=scene['paid']
        c['routine_retained']+=scene['paid'] and (not grades or grades['horizontal_admission']['landed'])
        if not grades:
            continue
        check=lambda key: bool(grades[key]['landed'] and grades[key]['answered'])
        c['admission_answered']+=check('horizontal_admission')
        c['ordinary_answered']+=check('ordinary')
        c['legacy_ranked_answered']+=check('legacy_ranked_reject')
        c['exclusive_matched_rescue']+=not scene['paid'] and check('horizontal_admission') and not check('ordinary') and not check('legacy_ranked_reject')
    return dict(c,advances=c['exclusive_matched_rescue']>=2 and c['routine_retained']==c['routine_controls'])


def run(stage):
    p=checked(); out=OUT if stage=='practice' else ROOT/'transfer.json.gz'
    if stage=='transfer':
        source=_read(OUT)
        if not source['complete'] or not source['summary']['advances']:
            raise ValueError('Physical outcomes did not support permission on held trajectories')
    doc=_read(SOURCE); cases=p['practice']+p['controls'] if stage=='practice' else p['assessment']
    ready=np.asarray(doc['ready']); settings=_read(PARAM)['settings']
    results=_read(out) if out.exists() else dict(protocol=_hash(PLAN),stage=stage,rows=[])
    if results['protocol']!=_hash(PLAN):
        raise ValueError('Paired acquisition in progress on different inputs')
    with np.load(mpc.BANK) as f:
        raw=mpc.DeepField(f,'local')
    with TemporaryDirectory(prefix='tt149-bounded-rates-') as work,school.enabled(),mpc.centered(ready):
        kernel=rates_kernel.kernel(work)
        cad=mpc.arena(width=64,height=48,detail='cad'); guard=school.CourtClearance(cad.model,articulated=True)
        try:
            for case in cases[len(results['rows']):]:
                started=process_time()
                i=case['i']; r,card=doc['rows'][i],doc['cards'][i]
                a=mpc.arena(width=64,height=48)
                axes=a._arm_ids[1][2]
                limits=(a._joint_increments[axes]*a.frameskip*rates_kernel.physics.SOLVER_SUBSTEPS,
                        a._joint_low[axes],a._joint_high[axes])
                actor=common.actor_factory(raw,limits)
                try:
                    common.resume(actor,BASE_BANK)
                    actor.begin()
                    if actor.priors.digest()!=r['memory']['before']:
                        raise ValueError('Not original acquired motor competence')
                    school.prefix(a,card,r,case['tick'],None,axes,window=0)
                    state=school.State(a)
                    data,reason=recover(actor,r,case,settings)
                    item=dict(case=case,condition=reason,branches={},prefix_real_event_count=len(a.events))
                    if data is not None:
                        if not np.allclose(data['q'],a.joints,atol=1e-12,rtol=0.) or not np.allclose(data['ref'],a.data.ctrl[axes],atol=1e-12,rtol=0.):
                            raise ValueError('Cached public joint state differs from original physical prefix')
                        tapes,note=generate(actor,data['old'],data['q'],data['ref'],limits,case['tick'])
                        old=verify.actuated(actor.engine,kernel,tapes,data['old'])
                        new=verify.actuated(actor.engine,kernel,tapes,data['new'])
                        issued,why=admit(old,new,tapes)
                        item.update(ordinary_search=note,condition=why,verified_command_sha256=[verify.signature(u) for u in tapes],
                                    legacy=old,horizontal=new,selected=issued,legacy_pv=data['old'].tolist(),horizontal_pv=data['new'].tolist(),
                                    cached_frames_read=data['causal_images'],declared_dense_spin_unused=data['spin_not_used'])
                        item['branches']=exchange(a,state,card,r,case,tapes,issued,guard)
                    item['cpu_s']=process_time()-started
                    results['rows'].append(item)
                    _write(out,results)
                    print(case['id'],'paid routine',case['paid'],item['condition'],
                          [(k,v['landed'],v['answered']) for k,v in item['branches'].items()],round(item['cpu_s'],2),flush=True)
                finally:
                    actor.close()
                    a.close()
        finally:
            cad.close()
    results.update(complete=len(results['rows'])==len(cases),summary=summarize(results['rows']))
    _write(out,results)
    print(results['summary'],flush=True)


def qualified_rejections(row):
    old,new=row['legacy'],row['horizontal']
    return [i for i in range(1,len(old)) if not old[i]['legal'] and new[i]['legal'] and new[i]['votes']]


def seal_ambiguity():
    book=_read(OUT)
    if not book['complete'] or book['summary']['advances']:
        raise ValueError('Separate mechanism audit is reserved for the stopped original policy')
    test_cases=[]
    for row in book['rows']:
        if row['condition']!='supported original incumbent':
            continue
        q=qualified_rejections(row)
        if q:
            k=min(q,key=lambda j:row['horizontal'][j]['score'])
            test_cases.append(dict(case=row['case'], hypotheses=dict(ordinary=0,horizontal_admission=k),
                                   tape_hashes=row['verified_command_sha256']))
    if sorted(x['case']['paid'] for x in test_cases)!=[False,True]:
        raise ValueError('Expected exactly one routine and one previously failed ambiguous offer')
    design=dict(source=_hash(OUT), base=_hash(PLAN), items=test_cases,
                scope='A distinct mechanism diagnostic after the untouched admission policy stopped. On both protected cases with a corroborated nominal rejection, compare that one selected signed tape with the exact recreated 30 Hz original incumbent from the same physically attained, unchanged incoming offer. The previously observed dense actor suffix can differ from the recreated fresh incumbent and is not a new control outcome. Count shared delivery, new native legal return, TT37 reply and exact safe signed rates separately. No modification of the frozen policy or assessment eligibility, no held release, no target or evaluator signal in the nomination.')
    if AMBIGUITY_PLAN.exists() and _read(AMBIGUITY_PLAN)!=design:
        raise ValueError('Changing frozen mechanism diagnostic')
    _write(AMBIGUITY_PLAN,design)
    print('sealed ambiguity',[(r['case']['id'],r['hypotheses']) for r in test_cases],flush=True)


def compare_ambiguity(*, complete_suffix=False):
    checked(); spec=_read(AMBIGUITY_PLAN)
    if spec['source']!=_hash(OUT) or spec['base']!=_hash(PLAN):
        raise ValueError('Locked ambiguity labels changed')
    doc=_read(SOURCE); ready=np.asarray(doc['ready']); settings=_read(PARAM)['settings']
    results=_read(AMBIGUITY) if complete_suffix else dict(protocol=_hash(AMBIGUITY_PLAN),rows=[])
    if results['protocol']!=_hash(AMBIGUITY_PLAN):
        raise ValueError('Incomplete issued suffix belongs to a different trial')
    resolved={r['case']['id']:r for r in results['rows']}
    with np.load(mpc.BANK) as f:
        raw=mpc.DeepField(f,'local')
    with school.enabled(),mpc.centered(ready):
        cad=mpc.arena(width=64,height=48,detail='cad'); guard=school.CourtClearance(cad.model,articulated=True)
        try:
            for named in spec['items']:
                start=process_time()
                case=named['case']; i=case['i']; t=case['tick']
                prior=resolved.get(case['id'])
                pending=named['hypotheses'] if prior is None else {k:named['hypotheses'][k] for k,v in prior['actual'].items()
                           if not v['answered'] and not any(e['kind']=='point' for e in v['events'])}
                if not pending:
                    continue
                r,card=doc['rows'][i],doc['cards'][i]
                a=mpc.arena(width=64,height=48); axes=a._arm_ids[1][2]
                limits=(a._joint_increments[axes]*a.frameskip*rates_kernel.physics.SOLVER_SUBSTEPS,
                        a._joint_low[axes],a._joint_high[axes])
                actor=common.actor_factory(raw,limits)
                try:
                    common.resume(actor,BASE_BANK); actor.begin()
                    school.prefix(a,card,r,t,None,axes,window=0)
                    physical=school.State(a)
                    data,reason=recover(actor,r,case,settings)
                    if data is None:
                        raise ValueError(reason)
                    tapes,note=generate(actor,data['old'],data['q'],data['ref'],limits,t)
                    if [verify.signature(path) for path in tapes]!=named['tape_hashes']:
                        raise ValueError('Reconstituting the exact nominated action cloud changed')
                    recorded=np.asarray(r['actions'][t:t+HORIZON])
                    live=exchange(a,physical,card,r,case,tapes,pending,guard,max_ticks=240 if complete_suffix else 104)
                    def delta(k):
                        z=tapes[k][:len(recorded)]
                        first=next((j for j, (u,v) in enumerate(zip(z,recorded,strict=True)) if np.max(abs(u-v))>1e-9),None)
                        return dict(first_changed_tick=None if first is None else t+first,
                                     signed_rate_rms=float(np.sqrt(np.mean((recorded-z)**2))))
                    for k,v in live.items():
                        v['referee_since_fork']={str(side):sum(e['kind']=='legal_return' and e['side']==side for e in v['events'])
                                                 for side in (1,-1)}
                    result=dict(case=case,decision=note,actual=live,actions=named['hypotheses'], archived_suffix_delta={k:delta(j) for k,j in named['hypotheses'].items()},
                                cpu_s=process_time()-start)
                    if prior is None:
                        results['rows'].append(result)
                    else:
                        prior['extended_suffixes']={}
                        for k,new in live.items():
                            old=prior['actual'][k]
                            nc,ne=len(old['controls']),len(old['events'])
                            if (school.digest_json(new['controls'][:nc])!=school.digest_json(old['controls'])
                                    or school.digest_json(new['events'][:ne])!=school.digest_json(old['events'])):
                                raise ValueError('Extending the same issued hold changed an earlier actual physical outcome')
                            prior['extended_suffixes'][k]=dict(old_count=nc,new_count=len(new['controls']),
                                prior_event_prefix_sha256=school.digest_json(old['events']),matched_prefix=True,
                                extra_real_suffix_controls=len(new['controls'])-nc,repeated_prefix_controls=nc+t,
                                resolution='answered' if new['answered'] else 'terminal' if any(e['kind']=='point' for e in new['events']) else 'right-censored')
                            prior['actual'][k]=new
                        prior['extension_cpu_s']=result['cpu_s']
                    _write(AMBIGUITY,results)
                    print(case['id'],[(k,v['landed'],v['answered'],v['referee_since_fork'],v['clearance']['samples']) for k,v in live.items()],result['archived_suffix_delta'],flush=True)
                finally:
                    actor.close();a.close()
        finally:
            cad.close()
    results['complete']=len(results['rows'])==len(spec['items'])
    _write(AMBIGUITY,results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('seal','practice','transfer','seal-ambiguity','ambiguity','complete-suffix'))
    d=p.parse_args()
    if d.mode=='seal':
        seal()
    elif d.mode=='seal-ambiguity':
        seal_ambiguity()
    elif d.mode=='ambiguity':
        compare_ambiguity()
    elif d.mode=='complete-suffix':
        compare_ambiguity(complete_suffix=True)
    else:
        run(d.mode)
