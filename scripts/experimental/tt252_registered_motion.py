"""Register an actually issued, paid whole strike using only public stereo and encoders."""

from argparse import ArgumentParser, Namespace
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt243_full_table as bench
from . import tt249_dynamics_scaffold as scaffold
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt33_joint import flight_at_plane
from .tt37_joint_capture import observed
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled
from .tt120_native_continuation import ContinuePlayer

ROOT=Path('artifacts/tt252_registered_motion')
PAID=scaffold.ROOT/'scaffold-demo.json.gz'
RAW=bench.ROOT/'full.json.gz'
NEIGHBORS=Path('artifacts/tt247_progressive_table/prior.json.gz')
ARCHIVE=ROOT/'public-traces.json.gz'
SOURCES=((PAID,10339,'teaching'),(RAW,10339,'unmodified'),(RAW,12257,'stock reference'),
         (NEIGHBORS,5212,'stock reference'),(NEIGHBORS,12387,'high neighbor'),(NEIGHBORS,4563,'low neighbor'))


def readout(a, camera, rig, c, row):
    mpc=bench.prior.mpc
    a.launch(row['shot'],card=c)
    a.partner.reset(seed=c['seed'])
    eye=mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye=mpc.LearnedOptics(eye.eye,bench.prior.course.OPTIC)
    axes=a._arm_ids[1][2]
    tick_rows=[]
    for tick, command in enumerate(row['actions']):
        q=a.joints.copy()
        ref=a.data.ctrl[axes].copy()
        x=observed(eye,tick,camera.capture() if tick%2==0 else None,q)
        flight=eye.eye.latest
        predicted=flight_at_plane(flight,tick*a.control_dt)
        d=dict(tick=tick, q=q.tolist(),ref=ref.tolist(),seen=None if x is None else x.tolist(),
               forecast=None if predicted is None else predicted.tolist(),
               fit_is_post_bounce=bool(flight is not None and flight.bounced),
               estimate_tick=None if flight is None else flight.time/a.control_dt,command=command)
        a.exchange(command,mpc.FAR_COMMAND)
        d['next_ref']=a.data.ctrl[axes].tolist()
        tick_rows.append(d)
    if digest_json(a.events)!=digest_json(row['events']) or digest_json(audit(a.events,opening_side=1))!=digest_json(row['score']):
        raise ValueError('Archived paid movement failed exact native replay')
    return tick_rows


def collect():
    start=process_time(); cases=[]
    ROOT.mkdir(exist_ok=True)
    for source,ident,role in SOURCES:
        d=_read(source)
        c,r=next((c,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==ident)
        with (enabled(),bench.centered(d['ready']),scaffold.teacher() if role=='teaching' else nullcontext(),
              closing(bench.full.arena()) as a):
            cam,rig,*_=bench.prior.mpc.resources(a)
            with closing(cam):
                rows=readout(a,cam,rig,c,r)
        hit=r['placements']['delivered'][0]['near_contact']
        dep=r['placements']['delivered'][0]
        cases.append(dict(source=str(source),source_sha256=_hash(source),role=role,c=c,ready=d['ready'],shot=r['shot'],rows=rows,
                          actual_score=r['score'],native_sha256=digest_json(r['events']),near_touch_s=None if not hit else hit['time'],
                          far_hit_s=dep['far_contact']['time'],bounce_s=dep['near_bounce']['time']))
        _write(ARCHIVE,dict(cases=cases,cpu_s=process_time()-start))
        print('public replay',role,ident,len(rows),flush=True)


# Fixed before testing. Anchor from the proven source, not held outcomes.

PLAN=ROOT/'protocol.json'
DT=1./60.
FEATURE_SCALE=np.array([.085,.075,.80,.85,1.05])
MIN_INBOUND=.13
PSD_LIMIT=1.65


def valid(f):
    return f is not None and -.08<=f[0]<=.90 and .78<=f[2]<=1.43 and -.75<f[6]<1.31


def template(case):
    hit=case['near_touch_s']
    if hit is None or not case['actual_score']['learner']:
        raise ValueError('Only real legal paid movements enter re-registration')
    end=int(np.ceil(hit/DT))+6
    start=next(r['tick'] for r in case['rows'] if r['tick']>case['far_hit_s']/DT and max(map(abs,r['command']))>.05)
    rows=case['rows'][start:end]
    if any(r['tick']!=start+j for j,r in enumerate(rows)) or len(rows)<30:
        raise ValueError('Incomplete issued stroke')
    return dict(source=case['native_sha256'],start=start,end=end,hit=hit/DT,
                rows=rows,ready=case['ready'])


def signed(f,g):
    return (np.asarray(f)[1:6]-np.asarray(g)[1:6])/FEATURE_SCALE


class RegisteredPlayer(ContinuePlayer):
    """Replay learned absolute joint references under a causal relative-phase clock."""
    def __init__(self,*a,lesson,**kw):
        super().__init__(*a,**kw)
        self.lesson=lesson
        self.source=lesson['rows']
        self.ref_trace=np.asarray([r['next_ref'] for r in self.source])
        self.physical_q=np.asarray([r['q'] for r in self.source])
        self.source_forecasts=[r['forecast'] for r in self.source]
        self.rate=(self.engine.twin._joint_increments[self.engine.actuators]*
                   (DT/self.engine.twin.model.opt.timestep))
        # Sum the minimum time for the ordered issued references, ignoring inertia.
        delta=np.diff(np.vstack([self.source[0]['ref'], self.ref_trace]),axis=0)
        pace=np.linalg.norm(delta/self.rate,axis=1,ord=np.inf)/.8
        hit=int(np.floor(lesson['hit']))-lesson['start']
        self.min_remaining=np.r_[np.cumsum(pace[:hit+1][::-1])[::-1], np.zeros(len(pace)-hit-1)]

    def begin(self):
        super().begin()
        self.registered=[]
        self.pending=None
        self.phase=None
        self.at=None
        self.forecast_tick=None
        self.disabled=False
        self.refused={}
        self.scale_xy=np.zeros(5)

    def register(self,tick,f,q,reference,exposure):
        if exposure==self.forecast_tick or not valid(f) or not MIN_INBOUND<=f[6]<1.27:
            return None
        self.forecast_tick=exposure
        best=None
        for j,g in enumerate(self.source_forecasts[:16]):
            if not valid(g) or abs(g[0]-f[0])>.115:
                continue
            shape=np.linalg.norm(signed(f,g),ord=np.inf)
            qgap=np.linalg.norm(q[:5]-self.physical_q[j,:5],ord=np.inf)
            refgap=np.linalg.norm(reference[:5]-np.asarray(self.source[j]['ref'])[:5],ord=np.inf)
            if shape>PSD_LIMIT or qgap>.18 or refgap>.19:
                continue
            lead=(f[0]-g[0])/DT
            predicted=tick+self.lesson['hit']-self.source[j]['tick']+lead
            if self.min_remaining[j]>predicted-tick+1.:
                continue
            score=.65*shape+2.5*(qgap+refgap)+abs(lead)*.33
            if best is None or score<best[0]:
                best=(float(score),j,lead,shape,qgap,refgap,predicted)
        if best is None:
            self.refused['no_shape_clock_body_agreement']=self.refused.get('no_shape_clock_body_agreement',0)+1
            self.pending=None
            return None
        last=self.pending
        self.pending=(tick,best[1])
        if last is None or not 0<=best[1]-last[1]<=6 or not 0<tick-last[0]<=4:
            return None
        return best

    def step(self,tick,eye,x,q,reference,base):
        fallback=super().step(tick,eye,x,q,reference,base)
        if self.disabled:
            return fallback
        e=eye.latest
        f=flight_at_plane(e,tick*DT)
        if self.phase is None:
            ex=None if e is None else round(e.time/DT)
            candidate=self.register(tick,f,q,reference,ex)
            if candidate is None:
                return fallback
            _,j,lead,shape,qgap,refgap,predicted=candidate
            self.phase=float(j)
            self.at=tick
            self.registered.append(dict(tick=tick,phase=self.phase,kind='accepted',lead_ticks=lead,
                                        shape=shape,encoder_gap_rad=qgap,reference_gap_rad=refgap,
                                        rated_min_ticks=float(self.min_remaining[j]),forecast_impact_tick=predicted))
        elif self.phase+1>=len(self.source) or (e is not None and e.velocity[1]>1.05):
            self.disabled=True
            self.registered.append(dict(tick=tick,kind='handback',phase=self.phase))
            return fallback
        else:
            next_phase=self.phase+1
            index=min(len(self.source_forecasts)-1,int(round(next_phase)))
            before=self.source_forecasts[index]
            if valid(f) and valid(before):
                # Do not jitter the physically issued source when forecast changes fall within two controls.
                drift=(f[0]-before[0])/DT
                if abs(drift)>2.:
                    next_phase-=float(np.clip(.11*drift,-.29,.29))
            self.phase=min(len(self.source)-1,next_phase)
        j=int(np.floor(self.phase))
        before=self.source_forecasts[j]
        goal=np.array([np.interp(self.phase,np.arange(len(self.source)),self.ref_trace[:,k]) for k in range(6)])
        phase_delta=None
        if valid(f) and valid(before):
            dx,dz=(np.asarray(f)[[1,2]]-np.asarray(before)[[1,2]])
            phase_delta=[float(dx),float(dz)]
            if max(abs(dx),abs(dz))>.004:
                end=min(len(self.source)-1,round(self.lesson['hit'])-self.lesson['start'])
                _,_,J,_=self.geometry.pose(self.physical_q[end,:5],jacobian=True)
                M=J[[0,2]]
                aim=np.clip([dx,dz],[-.065,-.045],[.065,.045])
                desired=np.clip(M.T@np.linalg.solve(M@M.T+.03**2*np.eye(2),aim),-.16,.16)
                self.scale_xy=.84*self.scale_xy+.16*desired
        goal[:5]+=min(1.,(tick-self.at+1)/10.)*self.scale_xy
        needed=float(np.linalg.norm((goal-reference)/self.rate,ord=np.inf))
        mismatch=float(np.linalg.norm(q[:5]-self.physical_q[j,:5],ord=np.inf))
        self.registered.append(dict(tick=tick,phase=self.phase,kind='command',rate_before_clip=needed,
                                    encoder_gap_rad=mismatch,xy_offset=phase_delta))
        if mismatch>.38 or not np.isfinite(needed):
            self.disabled=True
            self.registered.append(dict(tick=tick,kind='encoder_abort'))
            return fallback
        return goal


def obstruction(cases,t):
    result=[]
    audit=_read(scaffold.audit.ROOT/'dynamics.json')
    raw=next(r for r in audit['offers']['full'] if r['id']==10339)
    rclose=raw['cross']['-1.58']
    raw_path_tick=(next(c['far_hit_s'] for c in cases if c['role']=='unmodified')+rclose['time_from_far_contact_s'])/DT
    for c in cases:
        rows=[r for r in c['rows'] if r['tick']>=c['far_hit_s']/DT and valid(r['forecast']) and .1<r['forecast'][6]<1.3]
        first=rows[0] if rows else None
        strong=next((r for r in rows if r['forecast'][-1]<.2),None)
        ends=None if c['near_touch_s'] is None else c['near_touch_s']/DT
        result.append(dict(role=c['role'],id=c['c']['id'],first_valid=first,first_low_residual=strong,
                           native_contact_tick=ends,donor_back_depth_cross_tick=raw_path_tick if c['role']=='unmodified' else None))
    d=t['rows']; near=int(np.floor(t['hit']))-t['start']
    effort=float(sum(max(map(abs,r['command'])) for r in d[:near+1])/.8)
    return dict(samples=result,donor_rate_lower_bound_ticks=effort,donor_first_motion=t['start'],donor_paid_tick=t['hit'],
                donor_saturated_commands=sum(max(map(abs,r['command'])) >= .8-1e-9 for r in d[:near+1]),
                meaning='Exact ordered reference traversal cannot be compressed below the sum of per-edge maximum per-axis slew times even with ideal motors. A different movement, prefix registration or anticipatory positioning could have a different bound.')


def seal():
    d=_read(ARCHIVE)
    if len(d['cases'])!=len(SOURCES):
        raise ValueError('Incomplete paired optical receipts')
    t=template(d['cases'][0]); c=d['cases'][0]['c']
    plan=dict(practice=[c],assessment=[c],recordings_sha256=_hash(ARCHIVE),baseline_sha256=_hash(bench.SOURCE),
              teacher_sha256=_hash(scaffold.ROOT/'scaffold-replay.json'),
              phase_goals=[[1.12,.36],[1.075,.30]],
              design='Freeze the ordinary near bank. First retime and physically verify the paid TT249 motion on its known exact earned offer using only same-cycle public optical phase and encoders. Never use release IDs, opponent aim or native shot timestamps in actor decisions. Keep complete tether, actual commanded reference and actual arm constraints. If source qualifies with ≥10 registered controls and pays, compare ordinary and registered branches on up to two predeclared neighboring real TT249 teacher strokes changing phase but keeping the prescribed bounce. After each physically paid eligible lesson only, source memory can add that actual learned waveform. Stop a stage without a paid clean return before lower/speedier lessons. Assess unchanged wide once on original development and distinct previously untrained streams only if useful causal stage movement physically reproduced and shortened the timing difference. Count every physical episode. A transfer-free similarity gate is not evidence of generalization.')
    if PLAN.exists() and _read(PLAN)!=plan:
        raise ValueError('Optical phase assignment changed')
    if not PLAN.exists():
        _write(PLAN,plan)
    _write(ROOT/'timing-obstruction.json',obstruction(d['cases'],t))
    _write(ROOT/'paid-motion.json.gz',t)


@contextmanager
def phase_teacher(z):
    if z is None:
        with scaffold.teacher():
            yield
    else:
        with scaffold.teacher(), patch.object(scaffold,'GOAL',np.asarray(z)):
            yield


def play(stage, *, registered=True):
    p=_read(PLAN)
    if p['recordings_sha256']!=_hash(ARCHIVE) or p['baseline_sha256']!=_hash(bench.SOURCE):
        raise ValueError('Changed physical or policy setup')
    source=_read(ROOT/('paid-phase-1.json.gz' if stage in ('phase-2','neighbors') else 'paid-motion.json.gz'))
    if stage!='source':
        qualified=_read(ROOT/'source.json.gz')['rows'][0]
        if not (qualified['score']['learner'] and len(qualified['register']['steps'])>=11):
            return
    else:
        if not registered:
            raise ValueError('The source ordinary branch is already physically verified')
    path=ROOT/(stage + ('' if registered else '-ordinary')+'.json.gz')
    if path.exists():
        return
    mp=bench.prior.mpc
    original=mp.play

    def log(*a,**k):
        r=original(*a,**k)
        model=a[10]
        if registered:
            r['register']=dict(steps=model.registered,refused=model.refused,source=source['source'])
        return r
    def constructor(*a,**k):
        return RegisteredPlayer(*a,lesson=source,**k)
    if stage=='source':
        teacher=phase_teacher(None)
    elif stage in ('raw','neighbors'):
        teacher=nullcontext()
    else:
        teacher=phase_teacher(p['phase_goals'][int(stage.rsplit('-',1)[1])-1])
    assigned=PLAN if stage!='neighbors' else ROOT/'neighbors-protocol.json'
    if stage=='neighbors':
        manifest=_read(assigned)
        if not registered or manifest['reuse_sha256']!=_hash(ROOT/'paid-phase-1.json.gz') or manifest['baseline_sha256']!=_hash(NEIGHBORS):
            raise ValueError('Neighbor comparison lesson or ordinary tapes changed')
    args=Namespace(n=len(_read(assigned)['assessment']),mode='frozen',deck='assessment',cap=bench.CAP,
                   feeds=bench.FEEDS,resume=False)
    with teacher,patch.object(mp,'play',log):
        bench.evaluate(args,bench.SOURCE,assigned,path,actor=constructor if registered else ContinuePlayer)



def first_placement(row):
    o=row['placements']['delivered'][0]
    return o['far_contact'],o['near_bounce'],o['receive_line']


def qualified(row):
    offer=row['placements']['delivered'][0]
    seq=[a['tick'] for a in row['register']['steps'] if a['kind']=='command']
    return (row['score']['learner'] and row['score']['opponent']>=2 and offer['near_landed']
            and len(seq)>=10 and seq[-1]+1. >= offer['near_contact']['time']/DT)


def verify_and_acquire():
    from . import tt37_joint_report as witness
    p=_read(PLAN)
    for stage,goal in [('source',None),('phase-1',p['phase_goals'][0])]:
        src=ROOT/(stage+'.json.gz');d=_read(src);c=d['cards'][0];r=d['rows'][0]
        if not qualified(r):
            raise ValueError('Causal registration did not carry through a paid native contact')
        baseline=_read(PAID) if stage=='source' else _read(ROOT/'phase-1-ordinary.json.gz')
        old=next(q for k,q in zip(baseline['cards'],baseline['rows'],strict=True) if k==c)
        if digest_json(first_placement(old))!=digest_json(first_placement(r)):
            raise ValueError('Same scheduled far shot differed before a near return')
        with phase_teacher(goal),patch.object(witness,'arena',bench.full.arena):
            proof=witness.replay_case(d['ready'],'random',c,r)
        if proof['event_sha256']!=r['tt243']['event_sha256'] or proof['clearance']['penetration_samples']:
            raise ValueError('Physical regression or lost clearance')
        _write(ROOT/(stage+'-replay.json'),dict(tape_sha256=_hash(src),**proof))
        if stage=='phase-1':
            with enabled(),bench.centered(d['ready']),phase_teacher(goal),closing(bench.full.arena()) as a:
                cam,rig,*_=bench.prior.mpc.resources(a)
                with closing(cam):
                    rows=readout(a,cam,rig,c,r)
            first=r['placements']['delivered'][0]
            proved=template(dict(near_touch_s=first['near_contact']['time'],far_hit_s=first['far_contact']['time'],
                                 actual_score=r['score'],rows=rows,native_sha256=r['tt243']['event_sha256'],ready=d['ready']))
            _write(ROOT/'paid-phase-1.json.gz',proved)
        print('verified',stage,proof['own'],proof['clearance']['samples'],flush=True)
    held=_read(NEIGHBORS)
    cards=[next(c for c in held['cards'] if c['id']==i) for i in (12387,4563)]
    new=dict(assessment=cards,baseline=str(NEIGHBORS),baseline_sha256=_hash(NEIGHBORS),
             reuse_sha256=_hash(ROOT/'paid-phase-1.json.gz'),
             scope='Two prior diagnostic flight-shape neighbors, physically distinct measured releases and seeded after setting physical teacher goals. Neither lesson or prior optics used their actions to learn. One high miss and one lower deep miss already observed and not a fresh random panel. Use the completely original TT243 opponent and all assigned entire points, no difficulty adjustment or prefix tape. No more neighbor trials after this test.')
    name=ROOT/'neighbors-protocol.json'
    if name.exists() and _read(name)!=new:
        raise ValueError('Neighbor diagnostic assignment changed')
    _write(name,new)


def final_witness():
    from . import tt37_joint_report as witness
    from .tt244_fixed_stock_reach import StockReach, replay_row
    p=_read(PLAN)
    d=_read(ROOT/'phase-2.json.gz')
    c=d['cards'][0]; r=d['rows'][0]
    if qualified(r):
        with phase_teacher(p['phase_goals'][1]),patch.object(witness,'arena',bench.full.arena):
            rec=witness.replay_case(d['ready'],'random',c,r)
        if rec['event_sha256']!=r['tt243']['event_sha256'] or rec['clearance']['penetration_samples']:
            raise ValueError('Final assigned step failed independent replay')
        _write(ROOT/'phase-2-replay.json',dict(tape_sha256=_hash(ROOT/'phase-2.json.gz'),**rec))
    after=_read(ROOT/'neighbors.json.gz')
    before=_read(NEIGHBORS)
    pairs=[]
    with bench.centered(after['ready']),closing(bench.full.arena()) as a:
        reach=StockReach(a.model)
        for c,r in zip(after['cards'],after['rows'],strict=True):
            base=next(y for x,y in zip(before['cards'],before['rows'],strict=True) if x==c)
            left=replay_row(a,reach,c,base)
            right=replay_row(a,reach,c,r)
            with patch.object(witness,'arena',bench.full.arena):
                replay=witness.replay_case(after['ready'],'random',c,r)
            pair=dict(id=c['id'], baseline=left, registered=right, clearance=replay['clearance'])
            if digest_json(first_placement(base))!=digest_json(first_placement(r)):
                raise ValueError('Original measured neighboring flight changed before contact')
            pairs.append(pair)
            print('neighbor geometry',c['id'],[(f['offers'][0]['closest_to_attained_blade']['ball_surface_gap_m']) for f in (left,right)],flush=True)
    _write(ROOT/'neighbor-witness.json',dict(tape_sha256=_hash(ROOT/'neighbors.json.gz'),pairs=pairs))


def summarize():
    games={}
    for stage in ('source','phase-1','phase-1-ordinary','phase-2','phase-2-ordinary','raw','neighbors'):
        fp=ROOT/(stage+'.json.gz')
        d=_read(fp)
        if d['cards']!=[r['placements']['card'] for r in d['rows']]:
            raise ValueError('Incomplete TT252 pilot')
        games[stage]=d
    score={}
    source_by_stage={'source':PAID,'phase-1':ROOT/'phase-1-ordinary.json.gz',
                    'phase-2':ROOT/'phase-2-ordinary.json.gz','raw':RAW,'neighbors':NEIGHBORS}
    for k,src in source_by_stage.items():
        prior=_read(src)
        comparison={c['id']:r for c,r in zip(prior['cards'],prior['rows'],strict=True)}
        score[k]=[]
        for c,r in zip(games[k]['cards'],games[k]['rows'],strict=True):
            old=comparison[c['id']]
            a,b=(x['placements']['delivered'][0] for x in (old,r))
            row=dict(id=c['id'], arm=[old['score']['learner'],r['score']['learner']],far=[old['score']['opponent'],r['score']['opponent']],
                     identical_incoming=digest_json(first_placement(old))==digest_json(first_placement(r)),
                     same_issued=r['actions']==old['actions'],
                     first_different_control=next((j for j,(u,v) in enumerate(zip(old['actions'],r['actions'])) if not np.allclose(u,v,rtol=0.,atol=1e-9)),None),
                     physical_contact_s=[None if x['near_contact'] is None else x['near_contact']['time'] for x in (a,b)],
                     nominal_teacher_offer=r['tt243']['far_plan'][0].get('predicted_receiver'),
                     retained_use=r['register'], tape_sha256=_hash(ROOT/(k+'.json.gz')))
            score[k].append(row)
    _write(ROOT/'results.json',dict(protocol_sha256=_hash(PLAN),start_record_sha256=_hash(ARCHIVE),comparisons=score))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('collect','seal','source','phase-1','phase-2','raw','verify','neighbors','report','witness'))
    ap.add_argument('--ordinary',action='store_true')
    args=ap.parse_args()
    if args.stage=='collect':
        collect()
    elif args.stage=='seal':
        seal()
    elif args.stage=='verify':
        verify_and_acquire()
    elif args.stage=='witness':
        final_witness()
    elif args.stage=='report':
        summarize()
    else:
        play(args.stage,registered=not args.ordinary)
