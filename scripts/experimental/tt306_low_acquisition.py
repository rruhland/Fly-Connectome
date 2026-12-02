"""Bounded actual acquisition of a low-through primitive. No private scoring in the actor."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch

import numpy as np

from . import (tt273_cell_opponent as far, tt287_ordinary_cell_learning as ordinary,
               tt295_moving_capture as body, tt301_rotated_releases as rotation,
               tt302_original_stereo_replay as optics, tt306_low_through as motion)
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BallFlight, BladeIK, measured_launches
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write

ROOT=motion.ROOT
PLAN=ROOT/'protocol.json'
TRAIN=ROOT/'practice.json.gz'
GATE=ROOT/'acquisition.json'
SOURCE,GAME,MP,COURSE=motion.SOURCE,ordinary.GAME,ordinary.MP,ordinary.COURSE
SEED=306021226
ORIGINAL=far.portfolio
N_PRACTICE,N_HELD=12,8
# A fixed, moderately lower neighboring arrival family, with independent physical
# initial feeds and random distinct actual far targets. Subsequent deliveries are stock.
WINDOWS=(((-.216,-.116),(-1.271,-1.198),(1.007,1.049),(3.02,3.56)),
         ((-.216,-.116),(-1.271,-1.198),(.978,1.026),(3.07,3.60)))
DT=motion.DT


def menu(c,leg,fallback=True):
    if leg or 'tt306_block' not in c:
        return ORIGINAL(c,leg,fallback)
    rng=np.random.default_rng([c['seed'],SEED]);lo,hi=np.asarray(WINDOWS[c['tt306_block']]).T
    targets=[rng.uniform(lo,hi),rng.uniform(lo,hi),rng.uniform(lo,hi)]
    return [dict(rank=j,sector='core',stratum='tt306-practice-low',target=v.tolist()) for j,v in enumerate(targets)]


def seal():
    if PLAN.exists():
        return checked()
    if not motion.rehearsal()['pass_distinct_attained_authority']:
        raise ValueError('Dry body experiment did not establish genuinely separate issued action space')
    old=_read(rotation.PLAN)
    raw=measured_launches(ordinary.FEEDS); denied=set(); seeds=set()
    for f in ordinary.manifests(before=306):
        for r in ordinary.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if i in raw:
                denied.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    denied.update(_read(far.ATLAS)['source_releases'])
    candidates=[i for i in rotation.eligible(raw,denied,np.asarray(old['bounds'])) if i%16==14]
    rng=np.random.default_rng(SEED)
    unique=rng.choice(candidates,N_PRACTICE+N_HELD,replace=False)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:
            continue
        seeds.add(s);return s
    assignment=[dict(card(int(i),'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
                for j,i in enumerate(unique)]
    signs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    levels=[]
    for _ in range(N_PRACTICE//4):
        levels.extend(signs[rng.permutation(4)].tolist())
    work,exam=assignment[:N_PRACTICE],assignment[N_PRACTICE:]
    work=[dict(c,tt306_block=int(k>=4)) for k,c in enumerate(work)]
    pins=(rotation.PLAN,Path(__file__),Path(motion.__file__),motion.DRY,motion.DEMO,motion.DEMO_REWARD,SOURCE,
          ordinary.weights(SOURCE),ordinary.FEEDS,Path(far.__file__),far.ATLAS,far.ROUTES,*far.OFFER_SOURCES,
          COURSE.OPTIC,MP.BANK,Path(optics.__file__))
    p=dict(schema='tt306-attained-low-through-practice-v1',cap=240,ready=_read(SOURCE)['ready'],
           practice=work,assessment=exam,requested_axis_signs=levels,seed=SEED,windows=WINDOWS,
           shots={str(i):rotation.rotate(raw[int(i)]) for i in unique},raws={str(i):raw[int(i)] for i in unique},
           inputs={str(f):_hash(f) for f in pins},remaining_disjoint_recordings=len(candidates),
           gate='Early-exit after the fixed 12 physical starts unless two distinct adapted first episodes '
                'get an actual legal return and powered answer, and both parameter axes have two signs with '
                'timed public deflections or through-flight. Freeze a learned nonzero change independently of any '
                'held score. The eight sealed, unfiltered matched stock/zero/new whole points run only after that gate. '
                'Success requires improvement in an exact previously missed opening over both controls without lost paid openings.',
           observer='Only current and recent ordinary stereo plus measured own encoders, own issued reference '
                    'and exercise level are passed to the stroke. No native clock, position, intended portfolio, '
                    'case identity or existing planner acceptance is used. Compact public echo plus actual encoder '
                    'trajectory is used only after the movement. Standard public reward grades visits. Native evidence is assessment-only.',
           action='One low-set and thru-swing at the first coherent optically detected low opportunity. '
                  'This independently issued family never uses the incumbent slate. Before and after the bounded motion '
                  'the ordinary actor runs. None of the three arms writes the ordinary 768-row motor bank. Training alone '
                  'may update the two action parameters after each block of four assigned physical points.',
           training='Twelve distinct opposite-end recordings and streams, all counted once. Blocked, signed two-axis '
                    'exploration over distinct actual arrivals. First opponent portfolio is low practice-only while '
                    'later draws are ordinary. Stock hardware, exact legal physics and complete natural points in all arms. '
                    'No substitutions for lost feeds, fallbacks, optical censoring or actuator abstentions.',
           fresh='TT301 separate rotated population, original IDs equal to 14 mod 16. Includes failures, with no '
                 'selection based on any received or observed practice or assessment outcomes. Regular unconditioned TT273 held law.')
    _write(PLAN,p)
    print('TT306 sealed',len(candidates),[x['id'] for x in work],[x['id'] for x in exam],flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=d for f,d in p['inputs'].items()):
        raise ValueError('TT306 locked public, motor or evaluation input changed')
    return p


def level_fit(rows):
    """Small ridge response fit across randomized amplitudes, not a synthetic return grader."""
    active=[r['tt306'] for r in rows if r['tt306']['first'] is not None]
    records=[]
    for a in active:
        obs=a['public_outcome']; context=np.asarray(a['context'])
        learned_features=np.r_[1.,a['level'], (context-np.array([-.185,1.025,-3.23,.285]))/np.array([.10,.065,.70,.19])]
        records.append((a,obs,learned_features))
    reports={}; used=[]
    for name,get,target,scale in (
      ('early_gap',lambda p:p.get('signed_gap'),0.,.035),
      ('exit_y',lambda p:p.get('outbound',[None,None,None])[1],3.7,.9),
      ('exit_z',lambda p:p.get('outbound',[None,None,None])[2],2.8,1.),
      ('exit_x',lambda p:p.get('outbound',[None,None,None])[0],0.,.75)):
        values=[(a,v,x) for a,o,x in records if (v:=get(o)) is not None]
        if len(values)<6 or any(len({a['sign'][j] for a,_,_ in values})<2 for j in (0,1)):
            reports[name]=dict(n=len(values),supported=False)
            continue
        x=np.asarray([f for _,_,f in values]); z=np.asarray([v for _,v,_ in values])
        a=np.linalg.solve(x.T@x+np.diag([.005,.5,.5,1.15,1.15,1.15,1.15]),x.T@z)
        reports[name]=dict(n=len(values),supported=True,coefficients=a.tolist(),target=target,scale=scale)
        used.append((name,a,target,scale))
    if not any(k=='exit_y' for k,_,_,_ in used):
        return dict(center=[0.,0.],fit=reports)
    proposed=[np.array([u,v]) for u in (-.40,0.,.40) for v in (-.40,0.,.40)]
    def merits(q):
        signs=np.r_[1.,q,np.zeros(4)]
        return float(sum(((((a@signs)-target)/scale)**2)*(1.4 if r=='early_gap' else 1.)
                         for r,a,target,scale in used)+.60*(q@q))
    center=min(proposed,key=merits)
    if merits(center)>.92*merits(np.zeros(2)):
        center=np.zeros(2)
    return dict(center=center.tolist(),fit=reports)


class Actor:
    def __init__(self, arena, rig, model, level):
        self.ik=BladeIK(arena); self.rig=rig; self.flight=BallFlight(arena)
        self.model=model;self.level=np.asarray(level);self.bounds=(self.ik.low,self.ik.high)
        self.prior_track=None; self.plan=None; self.first=None; self.previous=None
        self.raw=[]; self.views=[]; self.enc=[]; self.gate=None; self.detector=None
        self.cpu=0.;self.control_log=[];self.try_log=[]
        self.open_started=None

    def install(self,eye):
        if self.detector is not None:
            return
        self.detector=eye.tracker.detector
        def tap(rgb,predicted):
            ans=self.detector(rgb,predicted)
            self.raw.append(None if ans is None else dict(center=ans.center.tolist(),clipped=ans.clipped))
            return ans
        eye.tracker.detector=tap

    def arm(self,tick,eye,x,q,ref,stock):
        st=process_time();self.install(eye)
        delta=np.zeros(5) if self.previous is None else (q[:5]-self.previous)/DT
        self.previous=q[:5].copy();n=tick*DT
        p,norm=self.ik.pose(q[:5]);self.enc.append([tick,*q,*p])
        if tick%2==0 and len(self.raw)==2:
            pt,e=optics.stereo_selected(self.raw,self.rig)
            self.views.append(dict(tick=tick,point=pt,reprojection_px=e))
        self.raw.clear()
        moving=x is not None and x[4]<-1.1 and -.68<x[1]<.22
        if moving and self.open_started is None:
            self.open_started=tick
        if (self.first is None and moving and tick-self.open_started<=27 and tick%2==0 and eye.latest is not None
                and not getattr(eye.latest,'clipped',False)):
            spin=getattr(eye.filter,'rotation',lambda _:np.zeros(3))(n)
            path=self.flight.path(x[:3],x[3:6],spin,1,bounced=bool(eye.latest.bounced),horizon=.60)
            if self.prior_track is not None:
                prev_tick,old=self.prior_track
                age=(tick-prev_tick)*DT
                if 0.<age<=4.*DT:
                    self.choose(n,tick,path,old,age,q,delta)
            self.prior_track=tick,path
        if self.plan is not None and n<=self.plan['hit']+.075:
            ans=motion.desired(self.plan,self.level,n,q[:5],delta,ref[:5],self.bounds,self.model)
            self.control_log.append(dict(tick=tick,q=q[:5].tolist(),v=delta.tolist(),xyz=p.tolist(),normal=norm.tolist(),
                                         reference=ref[:5].tolist(),
                                         goal=ans.tolist(),stock_goal=np.asarray(stock)[:5].tolist()))
            out=np.r_[ans,np.asarray(stock)[5]]
        else:
            out=stock
        self.cpu+=process_time()-st
        return out

    def choose(self,n,tick,path,old,age,q,dq):
        if not len(path):
            return
        up=body.flight_at(path,float(path[np.argmin(abs(path[:,2]+1.1)),0]))
        if up is None or abs(up[1]+1.1)>.020 or not .895<up[2]<1.015 or abs(up[0])>.27:
            return
        candidates=[]
        for depth in (-1.51,-1.60,-1.68):
            a=path[np.argmin(abs(path[:,2]-depth))]; eta=float(a[0]); b=body.flight_at(old,eta+age)
            if (abs(a[2]-depth)>.018 or not .145<=eta<=.455 or not .90<a[3]<1.075 or b is None
                    or np.linalg.norm(a[1:4]-b[:3])>.029):
                continue
            p,v=np.split((a[1:7]+b)*.5,2)
            s=motion.swing(self.ik,p,v,q[:5],dq,n,eta)
            if s is not None:
                candidates.append((float(np.linalg.norm(p-s['center']))+.05/eta,s))
        self.try_log.append(dict(tick=tick,opportunities=len(candidates),up=up.tolist()))
        if candidates:
            self.plan=min(candidates,key=lambda w:w[0])[1];self.first=tick

    def result(self):
        if self.first is None:
            return dict(first=None,level=self.level.tolist(),public_outcome=dict(kind='never_enacted'),
                        optical_opportunities=self.try_log,extra_cpu_s=self.cpu)
        q=self.plan; aim=int(round(q['hit']/DT)); scene=optics.scene(
            dict(stereo_exposures=self.views,encoder_blade=self.enc),aim-7,aim+16)
        obs=optics.compact_observer(scene)
        if obs['kind']=='observed_through_flight':
            pts=np.asarray(scene['stereo']); arm=np.asarray(scene['encoders'])
            j=np.flatnonzero((abs(pts[:,0]-aim)<=3)&(pts[:,2]<-1.33))
            if len(j)>=2:
                by=arm[np.searchsorted(arm[:,0],pts[j,0]),7:10]
                g=pts[j,1:]-by
                obs['signed_gap']=float(np.clip(g[np.argmin(abs(g[:,1])),2],-.18,.18))
        elif obs['kind']=='observed_deflection':
            at=obs['time_s']/DT
            if abs(at-aim)<=5.0:
                obs['intended_clock_close']=True
            else:
                obs=dict(kind='unresolved',reason='visible_deflection_outside_assigned_motion_clock',measured=obs)
        return dict(first=self.first,expected_encounter_tick=aim,level=self.level.tolist(),public_outcome=obs,
                    context=[float(q['b'][0]),float(q['b'][2]),float(q['incident'][1]),float(q['hit']-q['start'])],
                    planned_center=q['center'].tolist(),planned_normal=q['normal'].tolist(),
                    intended_ball=q['b'].tolist(),optical_opportunities=self.try_log,
                    issued_motion_window=self.control_log,stereo_window=scene,extra_cpu_s=self.cpu)


def run(role):
    p=checked(); practice=role=='practice'
    if not practice and not (_read(GATE)['advance'] and _read(GATE)['tape_sha256']==_hash(TRAIN)):
        raise ValueError('The sealed acquisition gate did not earn a held comparison')
    out=TRAIN if practice else ROOT/(role+'.json.gz')
    deck='practice' if practice else 'assessment'; cards=p[deck]
    history=_read(out)['rows'] if out.exists() else []
    boundary=_read(SOURCE)['rows'][-1]['memory']['after']
    if len(history)==len(cards):
        return _read(out)
    start=MP.play; original_records=MP.measured_launches
    body_model=np.asarray(_read(motion.DRY)['separate_public_motor_fit']['coefficients'])

    def measured(path):
        d=original_records(path)
        return d|{int(i):v for i,v in p['shots'].items()}

    def play(*args, **kw):
        env,rig,stride,lo,hi,c,shot,player=(args[j] for j in (0,2,3,4,5,7,8,10))
        cv=monotonic(); i=len(history)
        if c!=cards[i] or shot!=p['shots'][str(c['id'])]:
            raise ValueError('Play exactly the allocated independent physical launch')
        if practice:
            already=history[:i-i%4]
            chosen=level_fit(already)['center']; sign=p['requested_axis_signs'][i]
            level=np.asarray(chosen)+.63*np.asarray(sign)
        else:
            sign=[0,0]; chosen=_read(GATE)['learned_public_center']['center'] if role=='learned' else [0.,0.]
            level=chosen
        actor=Actor(env,rig, body_model,level) if role!='stock' else None
        trace=ordinary.active.Trace(env); step=player.step
        def direct(tick,eye,x,q,ref,base):
            original=step(tick,eye,x,q,ref,base)
            return actor.arm(tick,eye,x,q,ref,original) if actor is not None else original
        with patch.object(player,'step',direct),patch.object(env,'_contacts',trace.capture):
            row=start(*args, **kw)
        ledger=ordinary.resolved(row)
        if (row['memory']['before']!=boundary or row['memory']['after']!=boundary
                or ledger['normal_cap'] and row['score']['returns']<p['cap']):
            raise ValueError('Unexpected memory write, fit leakage or truncated physical game')
        if practice and row['placements']['requested'] and row['placements']['requested'][0]['portfolio']!=menu(c,0):
            raise ValueError('Actual practice used a different far target schedule')
        row['tt278']=trace.result(row['placements'],row['events'])
        row['tt287']=dict(ledger,wall_s=monotonic()-cv)
        public=actor.result() if actor else dict(first=None,level=list(level),public_outcome=dict(kind='stock'))
        delivered=row['placements']['delivered']; opening=delivered[0] if delivered else None
        touched=bool(opening and opening['near_contact']); paid=bool(opening and opening['near_landed'])
        tape=row['actions']
        changes=[]
        for w in public.get('issued_motion_window',[]):
            j=w['tick']; reference=np.asarray(w['reference']); issued=np.asarray(tape[j][:5])
            local=np.clip((np.clip(w['goal'],lo[:5],hi[:5])-reference)/stride[:5],-.8,.8)
            if not np.array_equal(local,issued):
                raise ValueError('Requested action did not issue under the standard actuator rails')
            baseline=np.clip((np.clip(w['stock_goal'],lo[:5],hi[:5])-reference)/stride[:5],-.8,.8)
            if not np.array_equal(issued,baseline):
                changes.append(j)
        acted=public['first'] is not None and bool(changes)
        opened=bool(opening and acted and opening['far_contact']['time']<=public['first']*DT and (
            len(delivered)<2 or delivered[1]['far_contact']['time']>public['first']*DT))
        row['tt306']=dict(public,sign=sign,learned_center_before=list(chosen),issued_different_from_ordinary_ticks=changes,
                         actual_first_authority=bool(opened),actual_first_offer=bool(opening),actual_first_touched=touched,
                         actual_first_paid=paid, actual_first_answered=bool(paid and len(delivered)>1),
                         actual_first_receive_line=opening['receive_line'] if opening else None,
                         terminal=row['events'][-1]['kind'],role=role)
        history.append(row)
        print(role,i+1,c['id'],row['score']['learner'],row['score']['opponent'],public['first'],
              public['public_outcome']['kind'],len(changes),flush=True)
        return row

    args=Namespace(n=len(cards),mode='frozen',deck=deck,cap=p['cap'],feeds=ordinary.FEEDS,resume=out.exists())
    with (patch.object(GAME,'full',far),patch.object(MP,'play',play),patch.object(MP,'measured_launches',measured),
          patch.object(far,'portfolio',menu if practice else ORIGINAL),
          patch.object(COURSE,'_checkpoint_writer',lambda _:ordinary.CourseGzip())):
        GAME.evaluate(args,SOURCE,PLAN,out,'full',ordinary.ContinuePlayer)
    return _read(out)


def practice_result(d):
    p=checked()
    if d['cards']!=p['practice'] or len(d['rows'])!=N_PRACTICE:
        raise ValueError('Missing some real practice starts')
    q=level_fit(d['rows']); stats=[r['tt306'] for r in d['rows']]
    labels=[a for a in stats if a['actual_first_authority'] and (
        a['public_outcome'].get('outbound') is not None or a['public_outcome'].get('signed_gap') is not None)]
    scored=[a for a in stats if a['actual_first_authority'] and a['actual_first_answered']]
    from .tt294_retention_report import held_stats
    v=dict(protocol=_hash(PLAN),tape_sha256=_hash(TRAIN),learned_public_center=q,
           advance=bool(len(scored)>=2 and len(labels)>=6 and q['center']!=[0.,0.]),
           booked=len(stats),legit_opening_offers=sum(a['actual_first_offer'] for a in stats),
           first_commits=sum(a['actual_first_authority'] for a in stats),first_signed_outcomes=len(labels),
           actuated_answered=len(scored),scorable_opening=sum(a['actual_first_paid'] for a in stats),
           physical=held_stats(d))
    _write(GATE,v)
    print({k:v[k] for k in ('booked','legit_opening_offers','first_commits','first_signed_outcomes','actuated_answered','advance')},flush=True)
    return v


def report_held():
    from .tt294_retention_report import held_stats,pair
    p=checked();d={k:_read(ROOT/(k+'.json.gz')) for k in ('stock','fixed','learned')}
    if any(x['cards']!=p['assessment'] or len(x['rows'])!=N_HELD for x in d.values()):
        raise ValueError('Need all three independent held roles on complete fixed docket')
    pairs={k:pair(d[k],d['learned']) for k in ('stock','fixed')}; flips={}
    for role,v in pairs.items():
        flips[role]=[dict(id=r['id'],**x) for r in v['per_start'] for x in r['actual_shared']
                     if x['before_leg']==x['after_leg']==0 and x['near_paid'][0]!=x['near_paid'][1]]
    authentic={q['incoming_sha256'] for q in flips['stock'] if q['near_paid']==[False,True]} & {
               q['incoming_sha256'] for q in flips['fixed'] if q['near_paid']==[False,True]}
    ids=sorted({q['id'] for q in flips['stock'] if q['incoming_sha256'] in authentic})
    witnesses={}
    for i in ids:
        for role,data in d.items():
            r=next(r for r in data['rows'] if r['shot']['id']==i)
            got=ordinary.fresh.replay_record(role,data,r)
            if got['clearance']['penetration_samples']:
                raise ValueError('New physical evidence includes a CAD penetration')
            witnesses[f'{role}-{i}']=got
    _write(ROOT/'held-results.json',dict(protocol=_hash(PLAN),learned=_read(GATE),
             roles={k:held_stats(v) for k,v in d.items()},pairs=pairs,flips=flips,native_replays=witnesses,
             paid_gain_no_paid_loss=bool(ids) and not any(w['near_paid']==[True,False] for vs in flips.values() for w in vs)))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','practice','stock','fixed','learned','report')); stage=a.parse_args().stage
    if stage=='seal':seal()
    elif stage=='practice':practice_result(run(stage))
    elif stage=='report':report_held()
    else:run(stage)
