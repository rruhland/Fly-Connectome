"""Value an early receiving option by a later state-dependent learned policy."""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt145_native_handoff as export
from . import tt46_continuous_season as season
from . import tt43_temporal_servo as servo
from . import tt51_afterstate as projection
from .tt19_view_full_game import digest_json
from .tt39_carry_joints import Carried
from .tt39_opportunity_map import projected_height
from .tt40_long_low import same_trace
from .tt4_transfer_trial import _hash,_read,_write
from .tt54_training_speedups import enabled

course=season.course
mpc=course.mpc
ROOT=Path('artifacts/tt145_two_clock')
PLAN=ROOT/'protocol.json'
DRY=ROOT/'authority.json.gz'
TRIAL=ROOT/'physical.json.gz'
SOURCE=Path('artifacts/tt111_fresh_continuation/live-192.json.gz')
EXTRA=(Path('artifacts/tt123_continual_transfer/post288.json.gz'),
       Path('artifacts/tt143_carry_the_teacher/assessment.json.gz'),
       Path('artifacts/tt143_carry_the_teacher/ordinary-36.json.gz'))
BANK=Path('artifacts/tt107_continued_interception/live-96.json.gz')
ATLAS=Path('artifacts/tt94_optical_rebound/earned-postures.npz')
STOP_Y=-.49
EARLIEST_Y=.12
EXPOSURE=.052
MAX_STEPS=28
INTEREST=6
DT=mpc.DT


def raw_goal(raw,home,x,q):
    cmd,confidence=raw.get(x,q)
    return home.copy() if cmd is None else home+confidence*(cmd-home)


class Admission:
    """Only public camera exposures establish an early inward motion."""

    def __init__(self):
        self.prev=None
        self.used=False

    def check(self,t,x,stamp):
        if x is None or stamp is None:return False
        if (x[4]>.95 and x[1]<.45):
            self.used=False
            self.prev=None
        if self.used or not EARLIEST_Y<x[1]<1.27 or x[4]>-1.05 or t*DT-stamp>EXPOSURE:
            return False
        z=self.prev
        if z is not None and z[0]==stamp:return False
        self.prev=(stamp,np.asarray(x).copy())
        if z is None or not 0.<stamp-z[0]<=.089 or np.linalg.norm(z[1][3:]-x[3:])>1.35:
            return False
        if x[1]>z[1][1]-.012:return False
        self.used=True
        return True


class PoseAtlas:
    def __init__(self,held=()):
        with np.load(ATLAS) as z:
            self.c,self.q,self.ap,ids=[z[k].copy() for k in ('context','prepare','approach','release_ids')]
        if set(ids)&set(held):raise ValueError('Fixed practice pose atlas overlaps the physical evaluation')
        self.release_ids=set(map(int,ids))

    def poses(self,x):
        d=np.sqrt(np.mean(((self.c-x)/np.array([.046,.13,.69,1.1]))**2,axis=1))
        ids=np.argsort(d)[:26]
        chosen=[]
        for k in ids:
            v=self.q[k]
            if any(np.linalg.norm(v-self.q[j])<.18 for j in chosen):continue
            chosen.append(int(k))
            if len(chosen)>=2:break
        return [(self.q[i],self.ap[i]) for i in chosen]


def smooth(s):
    s=np.clip(s,0.,1.)
    return s*s*(3.-2*s)


def root_candidates(actor,atlas,roll,x,q,ref):
    home=actor.priors.home
    neutral_goal=raw_goal(actor.raw,home,x,q)
    data=np.full((1,MAX_STEPS,17),np.nan)
    need=np.broadcast_to(neutral_goal,(1,MAX_STEPS,6)).copy()
    roll.trajectories(need,mpc.AIM,MAX_STEPS*DT,traces=data)
    trail=data[0]
    passes=np.flatnonzero(np.isfinite(trail[:,1]) & (trail[:,1]<STOP_Y-.025))
    if not len(passes):return None
    h=int(passes[0])
    if h<6:return None
    z=trail[:h+1]
    neutral=np.asarray([raw_goal(actor.raw,home,st[:6],st[6:11]) for st in z[:h]])
    if not np.isfinite(neutral).all():return None
    roots=[('nominal',neutral)]
    adv=np.minimum(np.arange(h)+7,h)
    alert=np.asarray([raw_goal(actor.raw,home,z[k,:6],z[k,6:11]) for k in adv])
    alert[:,:5]=neutral[:,:5]+np.clip(alert[:,:5]-neutral[:,:5],-.45,.45)
    roots.append(('advanced-field',alert))
    for i,(goals,_) in enumerate(actor.priors.priors(x,q,ref,4)):
        move=mpc.tail(goals,h)
        move[:,:5]=neutral[:,:5]+np.clip(move[:,:5]-neutral[:,:5],-.51,.51)
        if any(np.max(abs(v[:,:5]-move[:,:5]))<.11 for _,v in roots):continue
        roots.append((f'credited-{i}',move))
        if len(roots)>=4:break
    if z[-1,4]<-.9:
        hints=atlas.poses(projection.projected(z[-1,:6]))
        w=smooth((np.arange(h)+1.)/max(h-.5,1.))[:,None]
        for j,(pp,late) in enumerate(hints):
            candidate=neutral.copy()
            position=pp+(late-pp)*.10
            candidate[:,:5]+=.92*w*np.clip(position-neutral[:,:5],-.56,.56)
            if any(np.max(abs(v[:,:5]-candidate[:,:5]))<.085 for _,v in roots):continue
            roots.append((f'earned-prepare-{j}',candidate))
    roots=roots[:INTEREST]
    return h,roots,z


class Tail:
    """Run the unchanged late search on private, explicitly simulated reached states."""

    def __init__(self,outer):
        # Both twins are independently created; never pass a physical arena.
        with patch.object(mpc,'Fragments',lambda *_:outer.priors):
            self.actor=season.Player(mpc.BANK,outer.raw,variant='elastic',budget=28,coverage=outer.coverage)

    def close(self):
        self.actor.close()

    def tempo(self,actor,history,x,q):
        base=raw_goal(actor.raw,actor.priors.home,x,q)
        if len(history)>=7 and -.57<x[1]<1.35:
            inferred=q[:5]+actor.motor.predict(servo.feature(history[-7:]))[0]
            base[:5]+=.65*np.clip(inferred-base[:5],-.25,.25)
        return base

    def continue_plan(self,outer,vector,bounced,tick,history,audit=False):
        act=self.actor; eng=act.engine; a=eng.twin
        act.priors=outer.priors  # Read-only search; never invoke reward in a private world.
        act.begin()
        act.rng.bit_generator.state=deepcopy(outer.rng.bit_generator.state)
        path=[]
        epochs=[]
        n=5
        for j in range(2):
            export.install(a,vector,bounced,tick)
            x=np.r_[a.ball,a.velocity]
            q=a.joints.copy();ref=a.data.ctrl[eng.actuators].copy()
            hh=history+[np.r_[x,q[:5]]]
            base=self.tempo(act,hh,x,q)
            eng.bounced=bounced
            eng.previous=q;eng.rate=a.data.qvel[eng.dofs].copy()
            eng.tick=tick; eng.reference=ref.copy()
            # The virtual late policy acts on the *known predicted state* of
            # a world seeded only by public observations at the outer clock.
            # Real late observations are not available to this private world.
            if -1.62<x[1]<STOP_Y and x[2]>.77 and x[4]<-.9:
                with patch.object(eng,'sync',return_value=True):
                    season.Player.search(act,tick,x,q,ref,base)
            newest=act.notes[-1] if act.notes and act.notes[-1]['tick']==tick else {}
            lease=act.best if act.best is not None and 0<=tick-act.tick<act.lease else None
            w=mpc.tail(lease[tick-act.tick:],mpc.HORIZON) if lease is not None else np.tile(base,(mpc.HORIZON,1))
            epochs.append(dict(tick=tick,pv=x.tolist(),q=q.tolist(),qd=eng.rate.tolist(),ref=ref.tolist(),
                               chosen=newest.get('chosen'),nominal=int(newest.get('legal_trials',0)),
                               robust=int(newest.get('robust',0))))
            if j:
                path.append(w)
                break
            path.append(w[:n])
            # Real continuation of this selected five-tick lease, not a
            # copied ball or hand pose from the eventually played point.
            h=np.full((1,n,17),np.nan)
            following,_,_,_=export.export(eng.predict,w[:n][None],mpc.AIM,(n+.5)*DT,audit=audit,traces=h)
            if following[0] is None:
                path[-1]=w
                break
            vector,bounced=following[0]
            history=history+[z[:11] for z in h[0] if np.isfinite(z).all()]
            tick+=n
        return np.vstack(path),epochs


def rank_trials(root,roll,worlds,h):
    a=roll.arena
    mode=a._received_bounce
    tick=a.steps
    rows=[]
    for d in (0.,-1.,1.):
        export.install(a,root,mode,tick)
        if d:
            a.ball[:]+=d*np.array([.0022,-.003,.004])
            a.velocity[:]+=d*np.array([.024,.050,.105])
            a.data.qvel[a._ball_dof+3]+=11.+d*15.
        f=np.zeros((len(worlds),9)); W=np.stack(worlds)
        _,score=roll.trajectories(W,mpc.AIM,(h+mpc.HORIZON)*DT,feedback=f)
        value,legal=mpc.cost(score,f)
        rows.append((value,legal,score,f))
    export.install(a,root,mode,tick)
    x=[]
    for i in range(len(worlds)):
        legal=[bool(r[1][i]) for r in rows]
        rad=None if not legal[0] else float(rows[0][2][i,12])
        near=rows[0][3][i]
        x.append(dict(legal=legal,score=float(np.mean([v[0][i] for v in rows])),
                      radius=rad,modeled_touch=bool(near[1]>.5),closest_m=float(near[0])))
    return x


def choice(values):
    if not values or all(values[0]['legal']):
        return 0
    good=[i for i in range(1,len(values)) if all(values[i]['legal']) and values[i]['radius']<=.069]
    return min(good,key=lambda i:values[i]['score'],default=0)


class Player(season.Player):
    def __init__(self,*a,mode,atlas,**kw):
        super().__init__(*a,**kw)
        self.mode,self.atlas=mode,atlas
        self.tail_model=None

    def begin(self):
        super().begin()
        self.gate=Admission()
        self.prep=None
        self.notes_early=[]
        self.audit_handoff=False
        self.watched=True
        self.local_reason=None

    def close(self):
        if self.tail_model:self.tail_model.close()
        super().close()

    def plan_early(self,tick,x,q,ref):
        if not self.engine.sync():
            self.local_reason='public-sync-failed';return None,None
        roll=self.engine.predict
        start=export.pack(roll.arena)
        roots=root_candidates(self,self.atlas,roll,x,q,ref)
        if roots is None:
            self.local_reason='forecast-did-not-reach-handoff';return None,None
        h,programs,ray=roots
        initial=np.stack([p for _,p in programs])
        traces=np.full((len(initial),h,17),np.nan)
        # Snapshot steps are h, not a floating-point expiry at exactly h*DT.
        states,_,_,_=export.export(roll,initial,mpc.AIM,(h+.5)*DT,audit=self.audit_handoff,traces=traces)
        if states[0] is None:
            self.local_reason='nominal-handoff-not-precontact';return None,None
        if self.tail_model is None:self.tail_model=Tail(self)
        n=mpc.HORIZON+5
        tails=[]
        logs=[]
        nominal_tail=None
        for j,w in enumerate(states):
            if w is None:
                tails.append(None);logs.append(None);continue
            context=list(self.samples)+[z[:11] for z in traces[j] if np.isfinite(z).all()]
            path,detail=self.tail_model.continue_plan(self,*w,tick+h,context[-7:],audit=self.audit_handoff)
            tails.append(mpc.tail(path,n))
            logs.append(detail)
            if nominal_tail is None:nominal_tail=mpc.tail(path,n)
        def score(name):
            glued=[]
            for i,p in enumerate(initial):
                if name=='nested' and tails[i] is not None:end=tails[i]
                elif name=='hold':end=np.tile(p[-1],(n,1))
                else:end=nominal_tail
                glued.append(mpc.tail(np.vstack((p,end)),h+n+mpc.TAIL))
            outcomes=rank_trials(start,roll,glued,h)
            for k,state in enumerate(states):
                if state is None:
                    outcomes[k].update(legal=[False]*3,radius=None,unavailable=True)
            return outcomes
        test={k:score(k) for k in ('nested','fixed','hold')}
        picks={k:choice(v) for k,v in test.items()}
        y=ray[-1,:6]
        d=dict(tick=tick,horizon=h,early_pv=x.tolist(),planned_boundary=y.tolist(),
               roots=[k for k,_ in programs],predictions=test,reached=logs,choices=picks,
               early_goals=initial.tolist(),nominal_ray=ray.tolist())
        self.local_reason=None
        ix=picks.get(self.mode,0)
        if ix==0 or states[ix] is None:return d,None
        return d,dict(start=tick,commands=initial[ix],ray=ray.copy(),chosen=ix,logged=d)

    def step(self,tick,eye,x,q,reference,base):
        target=super().step(tick,eye,x,q,reference,base)
        stamp=eye.latest.time if eye.latest is not None else None
        admit=self.gate.check(tick,x,stamp)
        if admit and self.watched and self.mode!='stock':
            rec,self.prep=self.plan_early(tick,x,q,reference)
            if rec:self.notes_early.append(rec)
            else:self.gate.used=False
        if not self.prep:return target
        p=self.prep;i=tick-p['start']
        if (i>=len(p['commands']) or x is None or x[1]<STOP_Y or self.best is not None
                or abs(x[2]-p['ray'][i,2])>.071 or abs(x[0]-p['ray'][i,0])>.076):
            if 'ended' not in p['logged']:p['logged']['ended']=tick
            self.prep=None
            return target
        p['logged'].setdefault('issued',[]).append(tick)
        return p['commands'][i]


def roster():
    ROOT.mkdir(parents=True,exist_ok=True)
    docs={str(f):_read(f) for f in (SOURCE,*EXTRA)};base=_read(BANK)
    banned={r['id'] for r in base['cards']}|{9254,8831,15456,3431}
    banned|=PoseAtlas().release_ids
    for f in (mpc.BANK,course.PRACTICE):
        banned.update(z['card']['id'] for z in _read(f.with_suffix('.json'))['practice'])
    groups={k:[] for k in ('central-low','wing-low','ordinary-miss','ordinary-scored')}
    sources={f:_hash(Path(f)) for f in docs}
    for f,d0 in docs.items():
        if d0['ready']!=base['ready']:raise ValueError('Unchanged centered ready mismatch')
        for i,(c,r) in enumerate(zip(d0['cards'],d0['rows'])):
            if c['id'] in banned or c['opening']!='random' or c['profile']!='reach':continue
            if any(u['draw']!='random' for u in r['placements']['requested']):continue
            for o in r['placements']['delivered']:
                line=o.get('receive_line');hit=o.get('far_contact')
                if not line or not hit or not o.get('near_bounce'):continue
                h=float(projected_height(line));x=line['xyz'][0]
                k=None
                if h<1. and not o['near_landed']:
                    k='central-low' if abs(x)<.10 else 'wing-low'
                elif h>=1.047:k='ordinary-scored' if o['near_landed'] else 'ordinary-miss'
                if str(SOURCE)!=f and k!='ordinary-miss':continue
                if not k or hit['step']>(2200 if k=='ordinary-miss' else 620):continue
                groups[k].append(dict(id=c['id'],i=i,leg=o['leg'],role=k,height=h,x=x,
                                      archived_legal=bool(o['near_landed']),source=f,
                                      original_far_tick=hit['step'],native=sources[f]))
    chosen=[]
    used=set()
    for _ in range(3):
        for k in groups:
            a=next((q for q in groups[k] if q['id'] not in used),None)
            if a:chosen.append(a);used.add(a['id'])
    d=dict(schema='tt145-real-early-control-with-learned-tail-2',cases=chosen,
           hashes=sources|{str(x):_hash(x) for x in (BANK,BANK.with_suffix('').with_suffix('.npz'),
                                           mpc.BANK,course.PRACTICE,course.OPTIC,ATLAS)},
           correction='The initial prefix export was limited at exactly its floating point endpoint, which could fault '
                      'a precontact branch solely through numerical roundoff. The export cutoff now has a half-tick '
                      'extension but the number of issued steps is unchanged. Add three existing immutable original '
                      'ordinary-height misses because there are none in the 192-point primary source.',
           rule='Chronological first unique release per predeclared natural offer band. The 4 first roles '
                'are a public authority dry diagnostic only. These outcomes never train the actor. The rest '
                'remain nested versus fixed stock-tail controls on identical physical prefixes. The actual '
                'archive is a contextual evaluator, never a deployed feature. Both virtual branches use the '
                'same known physics and candidate list, with the same fallback and three-model acceptance. '
                'The early opportunity requires two fresh signed inward image estimates. '
                'The real subsequent late controller remains unchanged.')
    if not PLAN.exists():_write(PLAN,d)
    if _read(PLAN)!=d:raise ValueError('Changed public causal comparator')
    return d,docs


def make(raw,coverage,atlas,role,reserved):
    with patch.object(mpc,'Fragments',lambda b,e:Carried(b,e,practice=[course.PRACTICE],held=reserved)):
        obj=Player(mpc.BANK,raw,variant='elastic',budget=28,coverage=coverage,mode=role,atlas=atlas)
    q=_read(BANK); file=BANK.with_suffix('').with_suffix('.npz')
    with np.load(file) as v:initial=int(v['serial'])
    course.resume(obj,file,dict(q,rows=[None]*(initial-len(q['rows']))+q['rows']))
    return obj


def follow(a,resources,model,c,r,s,ready,dry=False,cached=None,measurement=False):
    cam,rig,stride,lo,hi=resources
    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
    model.begin();model.watched=False;model.audit_handoff=dry
    eye=mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye=mpc.LearnedOptics(eye.eye,course.OPTIC)
    ref=np.asarray(ready).copy()
    o=r['placements']['delivered'][s['leg']]
    first=int(o['far_contact']['step'])
    last=min(len(r['actions']),int(o['near_bounce']['step']))
    gate=Admission();selected=None;commands=[];prior_observed=False;missed=[];observations=[]
    body_trace=[];refresh=None
    for t in range(a.max_steps):
        q=a.joints.copy()
        x=mpc.observed(eye,t,cam.capture() if t%2==0 else None,q)
        stamp=eye.eye.latest.time if eye.eye.latest is not None else None
        if dry and first<=t<last:
            observations.append(dict(tick=t,stamp=stamp,pv=None if x is None else x.tolist()))
        candid=(first<=t<last and gate.check(t,x,stamp))
        if not dry and selected is None and candid and t<cached['public']['tick']:
            candid=False
            gate.used=False
        if selected is None and candid:
            prefix=[e for e in r['events'] if e['time']<=a.data.time+1e-8]
            if digest_json(prefix)!=digest_json(a.events):
                raise ValueError('Causal prelude did not reproduce the same native prefix')
            sig=dict(tick=t,encoder=q.tolist(),reference=ref.tolist(),input=x.tolist())
            if dry:
                model.engine.observe(t,eye.eye,q,ref.copy())
                model.samples.append(np.r_[x,q[:5]])
                result,_=model.plan_early(t,x,q,ref)
                if result is None:
                    missed.append(dict(tick=t,pv=x.tolist(),reason=model.local_reason))
                    gate.used=False
                    prior_observed=True
                else:return dict(public=sig,native_prefix=digest_json(prefix),rollout=result,failed=missed)
            else:
                if cached is None or sig!=cached['public']:
                    raise ValueError('Physical arm changed the known public early input')
                selected=t;model.gate.used=True
                d=deepcopy(cached['rollout'])
                ix=d['choices'].get(model.mode,0)
                if ix and d['reached'][ix] is not None:
                    model.prep=dict(start=t,commands=np.asarray(d['early_goals'][ix]),ray=np.asarray(d['nominal_ray']),
                                    chosen=ix,logged=d)
                    model.notes_early.append(d)
        if selected is None:
            if t>=last:return dict(public=None,rollout=None,failed=missed,observations=observations) if dry else None
            if not prior_observed:
                model.engine.observe(t,eye.eye,q,ref.copy())
                if x is not None and x[4]<-.9:model.samples.append(np.r_[x,q[:5]])
                else:model.samples.clear()
            prior_observed=False
            u=r['actions'][t]
        else:
            base=raw_goal(model.raw,ready,x,q) if x is not None and x[4]<-.9 else ready
            desire=model.step(t,eye.eye,x,q,ref,base)
            u=np.clip((np.clip(desire,lo,hi)-ref)/stride,-.8,.8).tolist()
            h=cached['rollout']['horizon'];i=t-selected
            if measurement and 0<=i<=h:
                # Evaluator only. The next fresh camera fit updates a second
                # private forecast; actual ball and motor velocities are never
                # transmitted back to either nominal model or acting policy.
                body_trace.append(dict(tick=t,truth=np.r_[a.ball,a.velocity].tolist(),q=q.tolist(),
                                       qd=a.data.qvel[a._near_dofs].tolist(),
                                       public=None if x is None else x.tolist()))
                if (i>=4 and i<h and refresh is None and x is not None and x[4]<-.9
                        and stamp is not None and abs(t*DT-stamp)<.007 and model.engine.sync()):
                    roll=model.engine.predict
                    traces=np.full((1,h-i+1,17),np.nan)
                    goal=np.broadcast_to(ref,(1,h-i+1,6)).copy()
                    roll.trajectories(goal,mpc.AIM,(h-i+1.5)*DT,traces=traces)
                    last_pv=traces[0,-1,:6]
                    refresh=dict(tick=t,first=x.tolist(),ordinary=np.asarray(cached['rollout']['nominal_ray'])[i,:6].tolist(),
                                 boundary=None if not np.isfinite(last_pv).all() else last_pv.tolist())
        ref=np.clip(ref+stride*u,lo,hi)
        commands.append(u)
        _,_,done,cap,_=a.exchange(u,mpc.FAR_COMMAND)
        if done or cap:break
        if selected is not None:
            d=a.point_placements()['delivered']
            if len(d)>s['leg']+1 and d[s['leg']+1]['near_bounce']:break
    if dry:return dict(public=None,rollout=None,failed=missed,observations=observations)
    events=a.events.copy();places=a.point_placements();legs=places['delivered']
    z=legs[s['leg']] if len(legs)>s['leg'] else None
    same=bool(z and all(same_trace(o[k],z[k]) for k in ('far_contact','near_bounce')))
    answered=bool(z and z['near_landed'] and len(legs)>s['leg']+1 and legs[s['leg']+1]['near_bounce'])
    return dict(actions=commands,events=events,placements=places,first=selected,same=same,
                legal=bool(z and z['near_landed']),answered=answered,early=model.notes_early,
                measurement=None if not measurement else dict(frames=body_trace,refreshed=refresh))


def dry_authority(rows):
    return [r['case']['id'] for r in rows if r.get('rollout') and
            (v:=r['rollout'])['choices']['nested']!=0 and v['reached'][v['choices']['nested']] is not None
            and not all(v['predictions']['nested'][0]['legal'])
            and np.max(abs(np.asarray(v['reached'][0][0]['q'])-v['reached'][v['choices']['nested']][0]['q']))>.055]


def run(dry,n):
    p,sources=roster(); guard_ids={x['id'] for x in p['cases']}
    a0=PoseAtlas(guard_ids)
    ready=np.asarray(sources[str(SOURCE)]['ready'])
    dest=DRY if dry else TRIAL
    if not dry:
        available=_read(DRY)
        if not dry_authority(available['rows']):
            raise ValueError('No public modeled early control authority on the disjoint diagnostic')
        # Entire reserve excludes the earlier model-check IDs from evaluation.
        seq=p['cases'][4:]
    else:
        seq=p['cases'][:4]
    d=_read(dest) if dest.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d['protocol']!=_hash(PLAN):raise ValueError('Changed native continuation case rule')
    rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with np.load(mpc.BANK) as z:raw=mpc.DeepField(z,'local')
    with enabled(),mpc.centered(ready):
        a=mpc.arena()
        resources=mpc.resources(a)
        try:
            for s in seq[len(d['rows']):n]:
                source=sources[s['source']]
                c,r=source['cards'][s['i']],source['rows'][s['i']]
                mode=make(raw,rank,a0,'stock',guard_ids)
                try:obs=follow(a,resources,mode,c,r,s,ready,dry=True)
                finally:mode.close()
                entry=dict(case=s,**obs)
                if not dry and obs['public']:
                    arms={}
                    for role in ('stock','fixed','nested'):
                        mode=make(raw,rank,a0,role,guard_ids)
                        try:
                            x=follow(a,resources,mode,c,r,s,ready,cached=obs)
                            if not x or not x['same']:raise ValueError('Changed the physical far contact or near bounce')
                            arms[role]=x
                        finally:mode.close()
                    entry['arms']=arms
                d['rows'].append(entry)
                d['complete']=len(d['rows'])==len(seq)
                _write(dest,d)
                z=obs['rollout']
                print('TT145',s['role'],s['id'],'horizon',None if z is None else z['horizon'],
                      'choices',None if z is None else z['choices'],
                      'actual',None if 'arms' not in entry else {k:v['legal'] for k,v in entry['arms'].items()},flush=True)
        finally:resources[0].close();a.close()
    print('authority',dry_authority(d['rows']),flush=True)


def smoke():
    from .tt37_optical_clinic import OpticalClinic
    eng=OpticalClinic(body=True);a=eng.twin
    try:
        a.ball[:]=[.025,.68,1.16];a.velocity[:]=[.19,-3.7,-.54]
        q=a.data.ctrl[eng.actuators].copy()
        n=11;b=np.broadcast_to(q,(2,n,6)).copy()
        b[1,:,3]-=.30
        states,u,_,_=export.export(eng.predict,b,mpc.AIM,n*DT,audit=True)
        if not all(s is not None for s in states):
            raise ValueError('Expected precontact handoff under both joint paths')
        q0=export.pack(a)
        obs=[]
        for k,(z,bounce) in enumerate(states):
            export.install(a,z,bounce,n)
            obs.append(np.r_[a.ball,a.velocity,a.joints])
        export.install(a,q0,False,0)
        if not np.allclose(obs[0][:6],obs[1][:6],rtol=0.,atol=2.e-12) or np.linalg.norm(obs[0][6:]-obs[1][6:])<.14:
            raise ValueError('Precontact probe did not isolate the intended simulated movement')
        print('nominal state export parity and handoff joint displacement',np.linalg.norm(obs[0][6:]-obs[1][6:]),flush=True)
    finally:a.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('plan','smoke','authority','physical'))
    p.add_argument('--limit',type=int,default=50)
    args=p.parse_args()
    if args.stage=='plan':roster()
    elif args.stage=='smoke':smoke()
    else:run(args.stage=='authority',args.limit)
