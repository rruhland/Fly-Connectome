"""Value a short issued joint program by several later real legal returns."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt55_paired_afterstate as paired
from . import tt107_resume_interception as continued
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card, opening_candidates
from .tt37_opponent import draw
from .tt39_carry_joints import Carried
from .tt37_opponent_audit import guarded, verify_clearance
from .tt63_fixture_qualification import GripClearance
from .tt54_training_speedups import enabled


ROOT=Path('artifacts/tt112_motor_utility')
PLAN=ROOT/'protocol.json'
WHOLE=ROOT/'whole.protocol.json'
MODEL=ROOT/'credit.npz'
REPORT=ROOT/'prediction.json'
SOURCE=Path('artifacts/tt107_continued_interception/live.json.gz')
MP=paired.mpc
SEASON=paired.season
COURSE=paired.course
H=6
CAP=3
LIMIT=410
SCALE=np.r_[.21,.28,.11,.76,1.30,.98,.72,.42,.39,.48,.57,.21,.22,.22,.25,.28,2.8,2.8,2.8,2.8,2.8]
STATE_BAND=2.15
ACTION_BAND=1.38
RIDGE=.19
MIN_SUPPORT=.20
MIN_CREDIT=.18
FEEDS=Path('/tmp/tt25-rallies.json')


def frames(x,q,ref,rate):
    return np.r_[x,q[:5],ref[:5]-q[:5],rate[:5]]/SCALE


def action(u):
    """Only actual native signed increments. No outcome or horizon oracle."""
    z=np.asarray(u)[:H,:5]
    if z.shape!=(H,5):raise ValueError('Need a complete common six-command interval')
    return np.r_[z[:3].mean(axis=0),z[3:].mean(axis=0)]/.39


def freeze(feeds):
    if PLAN.exists():raise ValueError('The exact fork assignment is already frozen')
    d=_read(paired.PLAN)
    files={p:[] for p in ('train','held')}; docs={}
    for cohort in files:
        for pos,s in enumerate(d[cohort]):
            rr=[]
            for arm in s['arms']:
                k=arm['path']; docs.setdefault(k,None)
                if docs[k] is None:docs[k]=_read(Path(k))
                rr.append(docs[k]['rows'][arm['row']])
            t=s['fork']; leg=s['leg']; impact=min(r['placements']['delivered'][leg]['near_contact']['time'] for r in rr)
            if impact<t*MP.DT+H*MP.DT-1e-8:continue
            stop=int(np.floor(impact/MP.DT+1e-8))
            xs=[np.asarray(r['actions'][t:stop]) for r in rr]
            changed=np.flatnonzero(np.any(xs[0]!=xs[1],axis=1))
            if not len(changed):raise ValueError('A registered change had no real pre-impact command')
            last=int(t+changed[-1]); n=last-t+1
            head=[r['actions'][t:t+H] for r in rr]
            late=[r['actions'][max(0,last-H+1):last+1] for r in rr]
            past=[e for e in rr[0]['events'] if e['time']<=t*MP.DT+1e-8]
            other=[e for e in rr[1]['events'] if e['time']<=t*MP.DT+1e-8]
            if digest_json(past)!=digest_json(other):raise ValueError('The public query was not same-state')
            files[cohort].append(dict(pos=pos,id=s['id'],index=s['pair_index'],leg=leg,tick=t,draws=[0] if cohort=='train' else [0,1],
                 command_start=t,command_last_before_either_contact=last,impact_margin_s=float(impact-t*MP.DT),
                 compared_preimpact_frames=n,first_head=head,retrospective_last_crop=late,
                 fixed_crop_energy=float(np.sum((np.asarray(head[0])-head[1])**2)),
                 full_preimpact_energy=float(np.sum((xs[0]-xs[1])**2)),
                 historical_outcomes=[min(CAP,r['score']['learner']-leg-1) for r in rr],
                 shared_prefix=digest_json(past)))
    trained={x['id'] for x in files['train']}
    if len(files['train'])<24 or len(files['held'])<12 or trained&{x['id'] for x in files['held']}:
        raise ValueError('Need independent release-grouped paired evidence')
    source=_read(SOURCE)
    blocked={s['id'] for k in ('train','held') for s in d[k]}
    for path in (SOURCE,SEASON.CARRY):
        x=_read(path);blocked.update(c['id'] for c in x['cards'][:len(x['rows'])])
    # Independently drawn measured openings. Candidate game outcomes are
    # completely unavailable while assigning this roster.
    rng=np.random.default_rng(112690)
    pool=[int(q['id']) for q in opening_candidates(MP.measured_launches(feeds)) if int(q['id']) not in blocked]
    roster=[dict(card(int(r),'full',j,int(rng.integers(1,2**30))),profile='reach',opening='random',
                 reply_seed=int(rng.integers(1,2**30))) for j,r in enumerate(rng.permutation(pool)[:8])]
    if len(roster)!=8:raise ValueError('Insufficient disjoint standard whole points')
    paths=[paired.PLAN,*paired.OUT.values(),*map(Path,docs),SOURCE,SOURCE.with_suffix('').with_suffix('.npz'),SEASON.CARRY,
           SEASON.CARRY.with_suffix('').with_suffix('.npz'),COURSE.OPTIC,MP.BANK]
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(PLAN,dict(schema='tt112-multi-return-action-credit-1',sources={str(p):_hash(p) for p in paths},feed=_hash(feeds),
          **files,standard_points=roster,normal_ready=source['ready'],cap=CAP,continuation_clocks=LIMIT,horizon=H,
          advance=dict(at_least_decisive_cases=5,minimum_half_difference=.075,cluster_bootstrap_lower_above=0.),
          scope='Aligned actual first six issued signed rates at the shared optical/encoder decision. Both actual candidate strokes predate either native impact. '
            'Replay an archived TT55 common draw and its already physically measured first next suffix unchanged. Then use the same frozen RGB/encoder receiver for up to two more actual own legal returns. '
            'The later far requests remain independent draws at their original ordinal using the identical card and law. Score excludes the chosen stroke and launch. '
            'Train on release-disjoint within-fork residuals. State-only, arm-aligned and within-fork shuffled evaluations are preregistered. '
            'The retrospective final pre-impact crop is an analysis-only, nondeployable control.'))
    print('TT112 locked',[(k,len(v)) for k,v in files.items()],[c['id'] for c in roster],flush=True)


def protocol():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['sources'].items()):raise ValueError('One of the physical sources changed')
    if any(_hash(Path(k))!=v for k,v in _read(paired.PLAN)['assets'].items()):
        raise ValueError('The original common receiver calibration changed')
    return p


def freeze_games(feeds):
    """Remove the whole-point carry's older ancestors before any candidate outcome."""
    if WHOLE.exists():raise ValueError('Whole-point docket is already registered')
    p=protocol()
    if _hash(feeds)!=p['feed']:raise ValueError('Changed measured natural launch set')
    past=set(_read(continued.PLAN)['training_releases'])
    for q in (SOURCE,SEASON.CARRY):
        d=_read(q);past.update(c['id'] for c in d['cards'][:len(d['rows'])])
    for path,key in [(MP.BANK.with_suffix('.json'),'practice'),(COURSE.PRACTICE.with_suffix('.json'),'practice'),
                     (SEASON.fresh.RISK,'rows')]:
        prior=_read(path)
        past.update(r['id'] if 'id' in r else r['card']['id'] for r in prior[key])
    past.update(r['id'] for k in ('train','held') for r in _read(paired.PLAN)[k])
    kept={r['id'] for r in p['standard_points']}
    rng=np.random.default_rng(11269113)
    feasible=[r['id'] for r in opening_candidates(MP.measured_launches(feeds)) if r['id'] not in (past|kept)]
    new=iter(rng.permutation(feasible)); cards=[]; replaced=[]
    for old in p['standard_points']:
        if old['id'] not in past:
            cards.append(old)
        else:
            ident=int(next(new));replaced.append([old['id'],ident])
            cards.append(dict(card(ident,'full',old['index'],int(rng.integers(1,2**30))),profile='reach',opening='random',
                              reply_seed=int(rng.integers(1,2**30))))
    _write(WHOLE,dict(main=_hash(PLAN),source_courses={str(q):_hash(q) for q in (continued.PLAN,SOURCE)},
                      cards=cards,excluded=sorted(past),removed_carry_ancestors=replaced,
                      scope='All releases from the untouched draft assignment except any demonstrated or earlier carried recording, which is replaced without reading training or held outcomes. Identical live opponent law, actor membrane, actuator range and initial motor carry in both whole-point arms. Both continue earning ordinary motor credit.'))
    print('TT112 whole approved roster',[r['id'] for r in cards],'carry ancestors removed',replaced,flush=True)


def prepare(a,res,actor,pair,row,arm):
    seen={}; old=MP.observed; t0=pair['fork']; prior=None
    axes=a._arm_ids[1][2]

    def watch(eye,t,photo,q):
        nonlocal prior
        x=old(eye,t,photo,q)
        if t==t0:
            ref=a.data.ctrl[axes].copy()
            rate=np.zeros_like(q) if prior is None else (q-prior)/a.control_dt
            seen.update(tick=t0,x=None if x is None else x.tolist(),q=q.tolist(),reference=ref.tolist(),rate=rate.tolist(),
                        input=None if x is None else frames(x,q,ref,rate).tolist(),
                        recent_bounce=bool(eye.eye.latest is not None and eye.eye.latest.bounced))
        prior=q.copy()
        return x

    with patch.object(MP,'observed',watch):
        data=paired.prepare(a,res,actor,pair['card'],row,arm,pair['ready'])
    if not seen:raise ValueError('Did not measure the common optical query before the stroke')
    return data,seen


def extend(a,res,actor,saved,pair,arm,drawn):
    """Reproduce the already scored first reply, then intervene no longer."""
    state,sensors,old_ref,inbound,prefix_n,_=saved
    state.restore(a); eye=sensors.install(actor)
    ref=old_ref.copy(); home=np.asarray(pair['ready']); image,_,stride,lo,hi=res
    k=arm['leg']; old_draw=paired.live.draw; seed=drawn['seed']; controls=[]
    done=capped=False

    def same_law(c,j,mode,rng):
        return old_draw(dict(c,reply_seed=seed) if j==k else c,j,mode,rng)

    with patch.object(paired.live,'draw',same_law):
        for t,u in enumerate(drawn['actions'],start=arm['anchor']):
            q=a.joints; u=np.asarray(u)
            x=MP.observed(eye,t,image.capture() if t%2==0 else None,q)
            inbound |= x is not None and x[4]<-.9 and x[1]<-.9
            actor.engine.observe(t,eye.eye,q,ref.copy())
            ref=np.clip(ref+stride*u,lo,hi)
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND)
        reproduced=a.events[prefix_n:]
        old=drawn['events']
        if digest_json(reproduced)!=digest_json(old) and (
                len(reproduced)!=len(old) or not all(paired.native.agrees(x,y) for x,y in zip(reproduced,old,strict=True))):
            raise ValueError('Archived first next physical events changed')
        first=audit(a.events,opening_side=1)['learner']-k
        if first!=int(drawn['landed']):raise ValueError('Archived actual first continuation outcome changed')
        mark=len(a.events)
        # Both arms begin the remaining continuation with no stored chosen
        # command lease. The actual images and encoder history are retained.
        for t in range(a.steps,a.steps+LIMIT):
            if done or capped or a.legal_returns>=k+1+CAP:break
            q=a.joints
            x=MP.observed(eye,t,image.capture() if t%2==0 else None,q)
            inbound |= x is not None and x[4]<-.9 and x[1]<-.9
            base=paired.base_goal(actor.raw,home,inbound,x,q)
            next_ref=actor.step(t,eye.eye,x,q,ref,base)
            u=np.clip((np.clip(next_ref,lo,hi)-ref)/stride,-.8,.8)
            controls.append(u.tolist())
            ref=np.clip(ref+u*stride,lo,hi)
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND)
        placements=a.point_placements()
        requested=placements['requested']
        if any(w['draw']!='random' or w['target']!=list(same_law(pair['card'],j,'random',None)[0])
               for j,w in enumerate(requested)) or requested[k]['target']!=drawn['goal']:
            raise ValueError('A common physical opponent draw changed')
    score=audit(a.events,opening_side=1)
    downstream=score['learner']-k
    if not first<=downstream<=CAP:raise ValueError('Wrong horizon or credited a prior stroke')
    return dict(seed=seed,first=first,score=downstream,terminal=bool(done or capped),horizon=downstream>=CAP,
                time_limited=bool(not (done or capped or downstream>=CAP)),
                replayed_suffix_sha256=digest_json(drawn['actions']),start_after_first=dict(step=arm['anchor']+len(drawn['actions']),events=mark),
                continuation=controls,events=a.events[mark:],requests=requested[k:],final=a.events[-1])


def run(cohort,n):
    p=protocol(); d=_read(paired.PLAN); old=_read(paired.OUT[cohort]); s=_read(SEASON.CARRY)
    path=ROOT/f'{cohort}.json.gz'; out=dict(protocol=_hash(PLAN),rows=[],complete=False)
    if path.exists():
        out=_read(path)
        if out['protocol']!=_hash(PLAN):raise ValueError('Wrong paired continuation docket')
    with np.load(MP.BANK) as f:raw=MP.DeepField(f,'local')
    coverage=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))
    docs={}; ready=None; a,res,actor=None,None,None
    try:
        with enabled(cameras=True,opponent=False):
            for spec in p[cohort][len(out['rows']):n]:
                pair=d[cohort][spec['pos']]; archive=old['rows'][spec['pos']]
                if pair['pair_index']!=spec['index'] or archive['pair_index']!=spec['index'] or archive['id']!=spec['id']:
                    raise ValueError('Mismatched native branch provenance')
                if ready!=pair['ready']:
                    if a is not None:
                        res[0].close();actor.close();a.close()
                    ready=pair['ready']
                    with MP.centered(ready):
                        a=MP.arena();res=MP.resources(a)
                        with patch.object(MP,'Fragments',lambda f,e:Carried(f,e,practice=[COURSE.PRACTICE],held=set())):
                            actor=SEASON.Player(MP.BANK,raw,variant='elastic',budget=28,coverage=coverage)
                        COURSE.resume(actor,SEASON.CARRY.with_suffix('').with_suffix('.npz'),s)
                forks=[]; reads=[]
                with MP.centered(ready):
                    for j,arm in enumerate(pair['arms']):
                        file=arm['path']
                        if file not in docs:docs[file]=_read(Path(file))
                        r=docs[file]['rows'][arm['row']]
                        saved,observation=prepare(a,res,actor,pair,r,arm);reads.append(observation)
                        draws=[extend(a,res,actor,saved,pair,arm,archive['branches'][j][k]) for k in spec['draws']]
                        forks.append(draws)
                if digest_json(reads[0])!=digest_json(reads[1]):
                    raise ValueError('The arms did not have the same available optical/encoder history')
                for x,y in zip(*forks,strict=True):
                    for v,w in zip(x['requests'],y['requests']):
                        if [v['reception'],v['target']]!=[w['reception'],w['target']]:
                            raise ValueError('Both actors must have the same random request prefix')
                out['rows'].append(dict(spec=spec,observed=reads[0],arms=forks))
                out['complete']=len(out['rows'])==len(p[cohort]);_write(path,out)
                print('motor credit',cohort,len(out['rows']),spec['id'],reads[0]['input'] is not None,
                      [[r['score'] for r in g] for g in forks],flush=True)
    finally:
        if a is not None:
            res[0].close();actor.close();a.close()


def gaussian(a,b,width):
    dx=np.asarray(a)[:,None,:]-np.asarray(b)[None,:,:]
    return np.exp(-.5*np.sum(dx*dx,axis=-1)/width**2)


class Credit:
    """State-conditioned contrast of actually issued actions, centered per pair."""
    def __init__(self,s,ab,y,coef=None):
        self.s=np.asarray(s); self.ab=np.asarray(ab)
        self.matrix=self.contrast(self.s,self.ab)
        self.system=self.matrix+RIDGE*np.eye(len(self.s))
        self.coef=np.linalg.solve(self.system,y) if coef is None else np.asarray(coef)

    def contrast(self,s,ab):
        z=self.ab; p=np.asarray(ab)
        state=gaussian(s,self.s,STATE_BAND)
        g=lambda x,y:gaussian(x,y,ACTION_BAND)
        return state*(g(p[:,0],z[:,0])-g(p[:,0],z[:,1])-g(p[:,1],z[:,0])+g(p[:,1],z[:,1]))

    def utility(self,s,a):
        a=np.atleast_2d(a); z=self.ab
        state=gaussian(np.repeat(np.asarray(s)[None],len(a),axis=0),self.s,STATE_BAND)
        aa,bb=gaussian(a,z[:,0],ACTION_BAND),gaussian(a,z[:,1],ACTION_BAND)
        k=state*(aa-bb)
        return k@self.coef,np.max(state*np.maximum(aa,bb),axis=1)


def pack(rows,kind='first_head'):
    valid=[r for r in rows if r['observed']['input'] is not None]
    s=np.array([r['observed']['input'] for r in valid])
    x=np.array([[action(u) for u in r['spec'][kind]] for r in valid])
    y=np.array([[np.mean([t['score'] for t in g]) for g in r['arms']] for r in valid])
    return s,x,y,valid


def gain(pred,target):
    return .5*np.sign(pred)*target


def metrics(pred,target,rng):
    active=np.abs(target)>1e-10
    decisions=np.abs(pred)>1e-10
    gains=gain(pred,target)
    gs=gains[rng.integers(len(gains),size=(6000,len(gains)))].mean(axis=1)
    return dict(n=len(target),decisive=int(active.sum()),called=int(decisions.sum()),
                correct=int(np.sum(active&decisions&(np.sign(pred)==np.sign(target)))),
                mean_extra_returns_over_balanced=float(gains.mean()),
                interval_low=float(np.quantile(gs,.025)),interval_high=float(np.quantile(gs,.975)),
                delta_mse=float(np.mean((pred-target)**2)))


def judge():
    p=protocol(); src={}
    for k in ('train','held'):
        path=ROOT/f'{k}.json.gz'; d=_read(path)
        if d['protocol']!=_hash(PLAN) or not d['complete']:raise ValueError('Finish the whole registered native replay')
        src[k]=d['rows']
    s,a,y,tr=pack(src['train']); hs,ha,hy,hv=pack(src['held'])
    if {r['spec']['id'] for r in tr}&{r['spec']['id'] for r in hv}:raise ValueError('Release leakage')
    true=hy[:,0]-hy[:,1]; diff=y[:,0]-y[:,1]; c=Credit(s,a,diff)
    predict=c.contrast(hs,ha)@c.coef
    early=c.contrast(hs,ha)
    rng=np.random.default_rng(112001987)
    signs=rng.choice([-1.,1.],(len(diff),2048)); coef_shuffled=np.linalg.solve(c.system,diff[:,None]*signs)
    shuffled=np.mean(gain(early@coef_shuffled,true[:,None]),axis=0)
    preference_shuffled_p=float((np.sum(shuffled>=gain(predict,true).mean()-1e-12)+1)/(len(shuffled)+1))
    # A state-only value can distinguish easier and harder starting cues,
    # but has exactly one value for the two actions at the common cue.
    gs=gaussian(hs,s,STATE_BAND)
    common=gs@y.mean(axis=1)/np.maximum(gs.sum(axis=1),1e-12)
    late_s,late_a,_,_=pack(src['train'],'retrospective_last_crop')
    rhs,late_h,_,_=pack(src['held'],'retrospective_last_crop')
    l=Credit(late_s,late_a,diff)
    late_predict=l.contrast(rhs,late_h)@l.coef
    archive_y=np.array([r['spec']['historical_outcomes'] for r in tr])
    naive=np.linalg.solve(c.system,archive_y[:,0]-archive_y[:,1])
    old=c.contrast(hs,ha)@naive
    first=np.array([[np.mean([t['first'] for t in g]) for g in r['arms']] for r in hv])
    matched_future=[]
    for r,v in zip(hv,predict,strict=True):
        after=[a['score']-b['score'] for a,b in zip(*r['arms'],strict=True) if a['first'] and b['first']]
        if after:matched_future.append((v,float(np.mean(after))))
    first_metric=metrics(predict,first[:,0]-first[:,1],rng)
    later_metric=metrics(*np.array(matched_future).T,rng) if matched_future else None
    d0,d1=np.asarray([[l['score']-r['score'] for l,r in zip(*row['arms'],strict=True)] for row in hv]).T
    repeated=(d0!=0)&(d1!=0)
    redraw=dict(both_decisive=int(repeated.sum()),same_direction=int(np.sum(repeated&(np.sign(d0)==np.sign(d1)))),
                mean_gain_when_one_draw_chooses_other=float((gain(d0,d1)+gain(d1,d0)).mean()/2.))
    residual=np.clip(common[:,None]+.5*np.c_[predict,-predict],0,CAP)
    full=metrics(predict,true,rng)
    loo=diff-c.coef/np.diag(np.linalg.inv(c.system))
    support=np.array([c.utility(v,z)[1].min() for v,z in zip(hs,ha,strict=True)])
    screened=np.where((support>=MIN_SUPPORT)&(np.abs(predict)>MIN_CREDIT),predict,0.)
    usable=metrics(screened,true,rng)
    max_c=p['advance']
    allowed=bool(full['decisive']>=max_c['at_least_decisive_cases']
                 and full['mean_extra_returns_over_balanced']>=max_c['minimum_half_difference']
                 and full['interval_low']>max_c['cluster_bootstrap_lower_above']
                 and usable['called']>=3 and usable['mean_extra_returns_over_balanced']>0)
    per=[]
    for i,r in enumerate(hv):
        spec=r['spec']
        per.append(dict(id=spec['id'],clock=spec['command_start'],last_preimpact_different=spec['command_last_before_either_contact'],
            fixed_crop_energy_fraction=spec['fixed_crop_energy']/max(spec['full_preimpact_energy'],1e-12),
            draws=[[t['score'] for t in j] for j in r['arms']],physical_delta=float(true[i]),model_delta=float(predict[i]),
            actual_first=first[i].tolist()))
    out=dict(protocol=_hash(PLAN),sources={k:_hash(ROOT/f'{k}.json.gz') for k in src},
             development=len(tr),assessment=len(hv),unobservable={k:len(v)-len(pack(v)[-1]) for k,v in src.items()},
             found_horizon={k:sum(t['horizon'] for r in v for branch in r['arms'] for t in branch) for k,v in src.items()},
             censored={k:sum(t['time_limited'] for r in v for branch in r['arms'] for t in branch) for k,v in src.items()},
             action_addition=full,state_only=metrics(np.zeros_like(true),true,rng),
             action_addition_under_live_confidence=usable,
             development_leave_one_release_out=metrics(loo,diff,rng),
             median_fixed_crop_energy_fraction=float(np.median([r['fixed_crop_energy_fraction'] for r in per])),
             state_only_level_mse=float(np.mean((common[:,None]-hy)**2)),
             state_action_level_mse=float(np.mean((residual-hy)**2)),shuffled_label_null=dict(
                 count=len(shuffled),p_ge_observed=preference_shuffled_p,
                 lower=float(np.quantile(shuffled,.025)),upper=float(np.quantile(shuffled,.975))),
             archival_policy_mixture=metrics(old,true,rng),retrospective_not_deployable=metrics(late_predict,true,rng),
             first_following_return=first_metric,after_both_first_returned=later_metric,
             between_native_draws=redraw,whole_point_candidate=allowed,held=per)
    np.savez_compressed(MODEL,protocol=_hash(PLAN),train=_hash(ROOT/'train.json.gz'),s=s,a=a,coef=c.coef)
    _write(REPORT,out)
    print('TT112 paired value',{k:v for k,v in out.items() if k not in ('held','protocol','sources')},flush=True)


def signed_head(goals,reference,actuator):
    """Shadow only the known actuator slew, never a predicted ball output."""
    stride,lo,hi=actuator
    ref=reference.copy(); rates=[]
    for q in goals[:H]:
        u=np.clip((np.clip(q,lo,hi)-ref)/stride,-.8,.8)
        rates.append(u)
        ref=np.clip(ref+stride*u,lo,hi)
    return np.array(rates)


class MotorRanker(SEASON.Player):
    def __init__(self,*args,value,actuator,**kw):
        super().__init__(*args,**kw)
        self.value=value;self.actuator=actuator

    def begin(self):
        super().begin()
        self.action_edits=[];self.action_robust=None;self.replaced=False

    def search(self,tick,x,q,reference,base):
        self.action_ref=reference.copy();self.action_tick=tick
        self.action_state=frames(x,q,reference,self.engine.rate)
        self.replaced=False
        super().search(tick,x,q,reference,base)
        if self.replaced and self.tick==tick:
            self.next=max(self.next,tick+H)
            self.lease=max(self.lease,H)

    def uncertainty(self,goals,nominal):
        out=super().uncertainty(goals,nominal)
        if self.in_rank:self.action_robust=out
        return out

    def robust(self,goals,rank,nominal):
        self.action_robust=None
        ordinary=super().robust(goals,rank,nominal)
        if self.action_robust is None or len(goals)<2:return ordinary
        agreement,quality=self.action_robust
        i=int(np.flatnonzero(rank==ordinary[0])[0])
        head=np.array([signed_head(g,self.action_ref,self.actuator) for g in goals])
        cues=np.array([action(z) for z in head])
        values,support=self.value.utility(self.action_state,cues)
        ok=(agreement>=max(1,agreement[i]))&(quality<quality[i]+.42)&(support>=MIN_SUPPORT)&(values>values[i]+MIN_CREDIT)
        ok&=np.linalg.norm(cues-cues[i],axis=1)>.10
        if support[i]<MIN_SUPPORT or not ok.any():return ordinary
        j=int(np.argmax(np.where(ok,values,-np.inf)))
        self.action_edits.append(dict(tick=self.action_tick,base=int(rank[i]),chosen=int(rank[j]),
                                      credit=values[[i,j]].tolist(),support=support[[i,j]].tolist(),
                                      agreement=agreement[[i,j]].tolist(),planned_first_rates=head[j].tolist()))
        self.replaced=True
        return int(rank[j]),int(agreement[j]),float(quality[j])


def games(kind,feeds):
    p=protocol(); decision=_read(REPORT); source=_read(SOURCE)
    if not decision['whole_point_candidate'] or decision['protocol']!=_hash(PLAN):
        raise ValueError('The independently validated action-added effect did not pass')
    bank=SOURCE.with_suffix('').with_suffix('.npz')
    if p['feed']!=_hash(feeds) or source['checkpoint_sha256']!=_hash(bank):raise ValueError('Whole-point carry or feed changed')
    whole=_read(WHOLE)
    if whole['main']!=_hash(PLAN) or any(_hash(Path(k))!=h for k,h in whole['source_courses'].items()):
        raise ValueError('Changed inherited release exclusions for whole points')
    cards=whole['cards']; ids={c['id'] for c in cards}
    if ids&{r['id'] for k in ('train','held') for r in p[k]}:raise ValueError('A value-training release entered whole play')
    with np.load(MODEL) as d:
        if str(d['protocol'])!=_hash(PLAN) or str(d['train'])!=decision['sources']['train']:
            raise ValueError('Mismatched trained action utility')
        value=Credit(d['s'],d['a'],np.zeros(len(d['s'])),d['coef'])
    with np.load(bank) as d:serial=int(d['serial'])
    source=dict(source,rows=[None]*(serial-len(source['rows']))+source['rows'])
    ready=p['normal_ready']; shots=MP.measured_launches(feeds); coverage=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))
    path=ROOT/f'games-{kind}.json.gz'; current=ROOT/f'games-{kind}.npz'
    result=dict(protocol=_hash(PLAN),whole_protocol=_hash(WHOLE),decision=_hash(REPORT),model=_hash(MODEL),
                condition=kind,cards=cards,ready=ready,rows=[])
    if path.exists():
        prior=_read(path)
        if any(prior[k]!=v for k,v in result.items() if k!='rows'):raise ValueError('Changed whole-point arms')
        result=prior
    with np.load(MP.BANK) as f:raw=MP.DeepField(f,'local')
    with MP.centered(ready),enabled():
        a=MP.arena(); res=MP.resources(a); cad=MP.arena(width=64,height=48,detail='cad'); actor=None
        try:
            with patch.object(MP,'Fragments',lambda b,e:Carried(b,e,practice=[COURSE.PRACTICE],held=ids)):
                args=dict(coverage=coverage,variant='elastic',budget=28)
                actor=(MotorRanker(MP.BANK,raw,value=value,actuator=res[2:],**args) if kind=='motor'
                       else SEASON.Player(MP.BANK,raw,**args))
            COURSE.resume(actor,bank,source)
            if result['rows']:COURSE.resume(actor,current,dict(result,rows=source['rows']+result['rows']))
            clear=GripClearance(cad.model,stock=True)
            for c in cards[len(result['rows']):]:
                guarded(a,clear); n=a.launches
                r=MP.play(a,*res,ready,c,shots[c['id']],raw,actor,COURSE.OPTIC,'live',240,progress=20)
                if a.launches!=n+1 or any(w['draw']!='random' or w['target']!=list(draw(c,j,'random',None)[0])
                                          for j,w in enumerate(r['placements']['requested'])):
                    raise ValueError('Changed normal uninterrupted physical opponent')
                verify_clearance(a)
                r['clearance']=a.clearance_result();r['action_edits']=getattr(actor,'action_edits',[])
                for ed in r['action_edits']:
                    t=ed['tick']; old=np.asarray(ed['planned_first_rates']); actual=np.asarray(r['actions'][t:t+H])
                    near=[e for e in r['events'] if t*MP.DT<e['time']<=(t+H)*MP.DT+1e-8 and e['kind']=='contact'
                          and e.get('side')==1]
                    changed=np.flatnonzero(np.any(np.abs(actual-old[:len(actual)])>1e-10,axis=1))
                    ed.update(native_rates=r['actions'][t:t+H],first_rate_mismatch=int(changed[0]) if len(changed) else None,
                              actual_contact_in_six_clock_window=bool(near))
                result['rows'].append(r);result['checkpoint_sha256']=COURSE.save(actor,current);_write(path,result)
                print('TT112 whole',kind,c['id'],r['score']['learner'],len(r['action_edits']),flush=True)
        finally:
            if actor is not None:actor.close()
            res[0].close();cad.close();a.close()


def compare():
    p=_read(WHOLE); paths=[ROOT/f'games-{k}.json.gz' for k in ('normal','motor')]
    a,b=(_read(k) for k in paths)
    if any(q['cards']!=p['cards'] or q['whole_protocol']!=_hash(WHOLE) or
           len(q['rows'])!=len(q['cards']) or q['model']!=_hash(MODEL) for q in (a,b)):
        raise ValueError('Incomplete comparison on the identical independent ordinary roster')
    if a['rows'][0]['memory']['before']!=b['rows'][0]['memory']['before']:
        raise ValueError('The two courses must share their initial live bank')
    result=[]
    for c,x,y in zip(a['cards'],a['rows'],b['rows'],strict=True):
        for r in (x,y):
            if (r['clearance']['penetration_samples'] or audit(r['events'],opening_side=1)!=r['score'] or any(
                    w['draw']!='random' or w['target']!=list(draw(c,k,'random',None)[0])
                    for k,w in enumerate(r['placements']['requested']))):
                raise ValueError('Whole-point tape is not legal CAD-clean standard play')
        t=next((i for i,(l,r) in enumerate(zip(x['actions'],y['actions'])) if l!=r),None)
        if t is None and x['actions']!=y['actions']:t=min(len(x['actions']),len(y['actions']))
        cuts=[[e for e in z['events'] if t is None or e['time']<=t*MP.DT+1e-8] for z in (x,y)]
        if digest_json(cuts[0])!=digest_json(cuts[1]):raise ValueError('Physical states differ before commands diverge')
        pp=[r['placements']['delivered'] for r in (x,y)]
        matched=bool(all(pp) and all(pp[0][0][k]==pp[1][0][k] for k in ('far_contact','near_bounce')))
        result.append(dict(id=c['id'],normal=x['score']['learner'],motor=y['score']['learner'],
                           first_difference=t,already_earned=audit(cuts[0],opening_side=1)['learner'],
                           first_offer_same=matched,motor_overrides=len(y['action_edits']),
                           cropped_issue_matches=sum(r['first_rate_mismatch'] is None for r in y['action_edits'])))
    aa=[r['normal'] for r in result]; bb=[r['motor'] for r in result]
    out=dict(whole_protocol=_hash(WHOLE),tapes={str(p):_hash(p) for p in paths},
             totals=[sum(aa),sum(bb)], peaks=[max(aa),max(bb)],games=result,
             cad_samples=[sum(r['clearance']['samples'] for r in d['rows']) for d in (a,b)])
    _write(ROOT/'whole-comparison.json',out);print(out,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('plan','whole-plan','train','held','judge','normal','motor','compare'))
    a.add_argument('--n',type=int,default=64);a.add_argument('--feeds',type=Path,default=FEEDS)
    z=a.parse_args()
    if z.mode in ('normal','motor'):games(z.mode,z.feeds)
    else:
        {'plan':lambda:freeze(z.feeds),'whole-plan':lambda:freeze_games(z.feeds),'judge':judge,'compare':compare,
         'train':lambda:run('train',z.n),'held':lambda:run('held',z.n)}[z.mode]()
