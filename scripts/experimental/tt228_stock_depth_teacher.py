"""A bounded native teacher for genuinely different centered receiving depths."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time, perf_counter
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from . import tt191_stock_branches as hinge, tt214_achieved_repertoire as timing
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt186_boundary import Drive, patch as blade_patch
from .tt225_transition_curriculum import flight
from .tt29_rally_physics import Rollout
from .tt37_bodycoach_windows import Reach
from .tt37_opponent_audit import CourtClearance
from .tt44_paired_credit import State
from .tt48_contact_patch import suffix
from .tt72_retarget_trajectory import FullPose

ROOT=Path('artifacts/tt228_stock_depth_teacher')
PLAN, OUT, SUMMARY=(ROOT/k for k in ('protocol.json','physical.json.gz','summary.json'))
REPEAT=Path('artifacts/tt129_failed_context/repeats.json.gz')
SOURCE=hinge.COURSE
MP=timing.MP
ROSTER=(('routine',15285,22),('routine',3234,41),('center-edge historical',12968,43),
        ('independent-center-low',7775,67),('independent-center-low',14183,159))
DEPTH=(-1.19,-1.23,-1.27,-1.31,-1.38,-1.46,-1.56,-1.65)
PACE=(3.18,3.68)
RADIUS=.052
ALIGN=.78
H=126
SHAPE_K=6
REFINE=13
ROOTS_PER_START=6
NOMINEES=5


def signs(f):
    return 1 if f.endswith('+') else -1


def previous_rim():
    r=next(r for r in _read(REPEAT)['rows'] if r['id']==12968)['arms']['stock'][0]
    if r['score']['learner']<1 or not r['placements']['delivered'][1]['near_bounce']:
        raise ValueError('Known true same-arrival edge benchmark unavailable')
    return r


def seal():
    d=_read(SOURCE); h=_read(hinge.OUT); entries=[]
    known=next(r for r in h['rows'] if r['offer']['id']==12968)
    edge=previous_rim()['placements']['delivered'][0]
    historical=dict(local_plus=known['families']['unlocked +'],local_minus=known['families']['unlocked -'],
                    edge_offer_sha256=digest_json([edge['far_contact'],edge['near_bounce'],edge['receive_line']]))
    for tag,id,i in ROSTER:
        c,r=d['cards'][i],d['rows'][i]; o=r['placements']['delivered'][0]
        if c['id']!=id or c['opening']!='random' or not o['near_bounce'] or not o['receive_line']:
            raise ValueError('Not the fixed natural receive')
        feat=flight(o['receive_line']); x,z=feat[:2]
        if tag=='routine' and (not o['near_landed'] or z<1.05):
            raise ValueError('Expected a historically paid ordinary control')
        if tag!='routine' and (abs(x)>.13 or z>=1.01 or o['near_landed']):
            raise ValueError('Unreturned centered low required')
        far=next(e for e in r['events'] if e['kind']=='separation' and e.get('collider')=='rival_racket')
        feed=next(e for e in r['events'] if e['kind']=='legal_return' and e.get('side')==1)
        forks=[int(np.ceil(e['time']/MP.DT-1.e-8)) for e in (far,feed)]
        fingerprint=digest_json([o['far_contact'],o['near_bounce'],o['receive_line']])
        if id==12968 and fingerprint!=historical['edge_offer_sha256']:
            raise ValueError('Known same-release edge payment is not this exact incoming')
        entries.append(dict(id=id,index=i,role=tag,card=c,x_m=x,h_m=z,forks=forks,delivery_sha256=fingerprint))
    p=dict(files={str(f):_hash(f) for f in (SOURCE,hinge.OUT,hinge.PLAN,REPEAT,
            Path(__file__).resolve().relative_to(Path.cwd()),Path('scripts/experimental/tt186_segments.cpp'),
            Path('scripts/experimental/tt29_rally_rollout.cpp'))},cases=entries,ready=d['ready'],historical=historical,
       ranges=dict(depths_m=DEPTH,forward_mps=PACE,targets_per_fork=ROOTS_PER_START,
            rate_knots=SHAPE_K,tracking_max_evaluations=REFINE,physical_nominees_per_low=NOMINEES),
       boundary='Teacher only. The original continuously randomized physical TT37 shot, unchanged launch, centered hardware, collision geometry, servo ramp, paddle, ball, stock start, torque envelope and original reply remain in every evaluated plant. No optical learner gets the native state, timing, candidate labels, or attained trajectory. Authorized native physical experiment, not a full new training/evaluation game.',
       method='First separately replay the actual original controls on two clean metered routine controls and recover a distinct calibrated answer on at least one. On the low launches independently try more than one depth and both wrist/face signs. Measure the unobstructed natural incoming from a stock command continuation, without removing colliders. Retarget witnessed stock joint geometry for actual observed postbounce depths. Seed real rate-limited reference windows from both immediately after actual far separation and immediately after actual feeding far bounce, then use direct finite-difference native actuator refinement over smooth coordinated rate shapes. The earlier start may explain prepositioning authority, but is not public legal assistance by itself. A private native rollout ranks each complete rate tape and explores a fixed small bank of timings. Physically issue at most five distinct finalists per low in the original plant regardless of simulated success. Preserve failed CAD, achieved speed and geometry, all physical opponent answers, and an exact event replay on any qualifying new control.',
       gate='Both original routine physical replays must pay with powered legal next return; at least one genuinely different routine path must meet radius<=52mm, alignment>=.78, net-free, no CAD penetration, powered legal next answer. Same result on each low independently. Demonstrating a reusable family requires at least two independent low releases with actual clean support, not several tapes or opponent replies for one release. No ordinary evaluation or training admission from this diagnostic, regardless of gain.')
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Changed frozen scope or prior data')
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(PLAN,p)
    print('TT228 fixed cases',[(v['id'],v['role'],v['forks']) for v in entries],flush=True)


def setup(a,r,c):
    a.launch(r['shot'],card=c)
    a.partner.reset(seed=c['seed'])


def prefix(a,r,c,fork):
    setup(a,r,c)
    for u in r['actions'][:fork]:
        a.exchange(u,MP.FAR_COMMAND)
    events=[e for e in r['events'] if e['time']<=a.data.time+1e-8]
    if digest_json(events)!=digest_json(a.events):
        raise ValueError('Changed original referee before activating teacher')
    return State(a)


def event_net(res):
    n=bool(res.get('net_native_microsteps'))
    t=next((x['time'] for x in res['events'] if x['kind']=='contact' and x.get('side')==1),None)
    end=next((x['time'] for x in res['events'] if x['kind']=='legal_return' and x.get('side')==1 and t is not None and x['time']>t),None)
    return bool(n and t is not None and any(t<=u<end+1.e-8 if end is not None else t<=u for u in res['net_native_microsteps']))


def replay(a,snap,c,r,u,guard):
    original=a._contacts; exchange=a.exchange; net=[]; controls=[]; ball=a._geom_ids['ball']; mesh=a._geom_ids['net']
    def check(incoming):
        if any(h.efc_address>=0 and set(h.geom)=={ball,mesh} for h in a.data.contact):
            net.append(float(a.data.time))
        return original(incoming)
    def issue(s,f):
        controls.append(np.asarray(s).tolist())
        return exchange(s,f)
    with patch.object(a,'_contacts',check), patch.object(a,'exchange',issue):
        try:
            res=suffix(a,snap,c,r,dict(leg=0),u,clearance=guard)
        except ValueError as e:
            if str(e)!='The branch did not receive the same physical delivery':raise
            return dict(qualified=False,landed=False,answered=False,actual=None,net_native_microsteps=net,
                        controls=controls,events=list(a.events),clearance=a.clearance_result(),same_receive_line=False,
                        invalid_delivery=str(e))
    old=r['placements']['delivered'][0]; got=res['delivered']
    res['same_receive_line']=digest_json(got['receive_line'])==digest_json(old['receive_line'])
    if got['receive_line'] is not None and not res['same_receive_line'] and not res['actual']:
        raise ValueError('The same ball changed before any learner impact')
    # The requested shallower contact can be after legal bounce but before the
    # ordinary y=-1.1 receipt only if someone changes the depth policy.
    res['net_native_microsteps']=net
    res['near_shot_netted']=event_net(res)
    t=res['actual']
    res['qualified']=bool(res['same_receive_line'] and res['landed'] and res['score']['opponent']>=2 and t is not None
                      and t['radius']<=RADIUS and t['alignment']>=ALIGN and not res['near_shot_netted']
                      and not res['clearance']['penetration_samples'])
    return res


def physical_arc(a,c,r,fork):
    old=r['placements']['delivered'][0]; snap=prefix(a,r,c,fork)
    hook=a._contacts
    # A genuine harmless command continuation, not a collision-disabled ball.
    for branch,pan in enumerate((0.,-.56,.56)):
        snap.restore(a); samples=[]
        def note(inc):
            hook(inc)
            p=a.ball.copy();v=a.velocity.copy()
            if a._last_hitter==-1 and a._received_bounce and a.contacts==0 and v[1]<-1. and p[1]<-1.11:
                samples.append((float(a.data.time),p,v,a.spin.copy()))
        with patch.object(a,'_contacts',note):
            for i in range(100):
                cmd=np.zeros(6);cmd[0]=pan if i<17 else 0.
                _,_,end,cap,_=a.exchange(cmd,MP.FAR_COMMAND)
                if end or cap or samples and samples[-1][1][1]<-1.70:
                    break
        if not samples or samples[-1][1][1]>-1.65:
            continue
        got=a.point_placements()['delivered'][0]
        sig=lambda x:digest_json([x['far_contact'],x['near_bounce'],x['receive_line']])
        if sig(got)!=sig(old):
            raise ValueError('Native arc collection did not see the archived same ball')
        return samples,dict(branch=branch,actual_steps=a.steps-fork,deepest_y=float(samples[-1][1][1]))
    raise ValueError('Could not collect a contact-free diagnostic arc on assigned plant')


def required(ball,v,pace):
    at=(.55-ball[1])/(.90*pace); net=-ball[1]/(.955*pace)
    z=max((.782-ball[2])/at+4.905*at,(.963-ball[2])/net+4.905*net)
    out=np.array([(-.11*ball[0]-ball[0])/at,pace,z]); n=out-v;n/=np.linalg.norm(n)
    return out,n


def roots(ik,clear,live,seedsets,arc):
    entries=[]; stats=Counter()
    for dep in DEPTH:
        time,b,v,_=min(arc,key=lambda s:abs(s[1][1]-dep))
        if abs(b[1]-dep)>.016:continue
        for pace in PACE:
            out,n=required(b,v,pace)
            for f,hints in seedsets.items():
                sign=signs(f); found=[]
                for q0 in hints:
                    q,ax,radius,dot,_=hinge.fit(ik,b,n,sign,q0,f)
                    if any(np.linalg.norm(x-q)<.08 for x in found):continue
                    found.append(q); stats[f]+=1
                    if not (.014<ax<.038 and radius<=.062 and dot>.91):continue
                    if not clear.clear(q):
                        stats['pose-cad-rejected']+=1; continue
                    c,R,J,W=ik.frame(q,True)
                    normal=sign*R[:,2]
                    off=b-c-normal*(ax-.006)
                    jp=J+np.cross(W.T,off).T
                    up=np.array([0.,0.,1.])-normal[2]*normal;up/=np.linalg.norm(up)
                    v_need=np.array([(out@n+.69*(v@n))/1.69,.35+.085*out[2]])
                    A=np.stack((n@jp,up@jp))
                    lim=hinge.interval(live,q,A,b,v_need,ik.low,ik.high,span=.15)
                    qd=np.array(lim['q_velocity']) if lim else np.linalg.lstsq(A,v_need,rcond=None)[0].clip(-2.2,2.2)
                    rec=dict(time=time,depth=float(b[1]),pace=pace,face=f,q=q.tolist(),dq=qd.tolist(),
                             native_ball=b.tolist(),native_incoming=v.tolist(),normal=n.tolist(),outgoing=out.tolist(),
                             pose_patch_m=radius,dot=dot,conditional_margin=None if lim is None else lim['margin'],
                             straight_from_home=clear.route(clear.ready[0],q,steps=8))
                    entries.append(rec)
    return entries,dict(seeds=dict(stats),geometric_roots=len(entries))


def goal_path(q0,q,dq,stride,lo,hi,eta,lead):
    k=int(np.ceil(eta/MP.DT))+2; t=np.arange(1,k+1)*MP.DT
    support=max(.054,min(.145,.23*eta))
    # Reach a prepose before accelerating into the actual away/up patch.
    off=lead*np.minimum(.19,.065*np.abs(dq))*np.sign(dq)
    aim=q-.68*support*dq+off
    soft=np.clip(t/max(.055,eta-support),0.,1.)
    soft=1.-(1.-soft)**1.22
    pre=q0+soft[:,None]*(aim-q0)
    z=np.clip((t-eta+support)/support,0.,1.25)
    pre+=z[:,None]**1.55*(q+off-aim)
    move=np.diff(np.vstack([q0,pre.clip(lo,hi)]),axis=0)/stride
    return np.clip(move,-.8,.8)


def spline(k):
    t=np.linspace(0,1,k); s=np.exp(-.5*((t[:,None]-np.linspace(0,1,SHAPE_K))/.125)**2)
    return s/s.sum(axis=1,keepdims=True)


def endpoint(x,ball,iv,n,vo,sign):
    face,ax,rad,patch_v=blade_patch(x,ball,sign)
    outgoing=iv+1.69*max(0.,(patch_v-iv)@face)*face
    return np.r_[150*(ax-.026),105*max(0.,rad-.031),7.5*(face-n), (outgoing-vo)*np.array([1.1,1.6,1.5])],dict(
                axial_m=ax, radius_m=rad, face_alignment=float(n@face), predicted_departure=outgoing.tolist(),patch_velocity=patch_v.tolist())


def fit_shape(drive,base,last,target,limit):
    b=spline(len(base)); x=np.zeros((SHAPE_K,5))
    convert=lambda z:np.clip(base+b@z.reshape(x.shape),-.8,.8)
    def eval(z):
        u=convert(z); _,t,stats=drive.motion(None,u,last)
        val,measurement=target(t)
        return np.r_[val,.026*z],dict(measurement,weighted_terminal_error=float(np.linalg.norm(val)),
                       max_actual_load_clip_fraction=(stats[10:]/((len(u)-1)*drive.micro+last)).tolist())
    z=x.ravel()
    res=least_squares(lambda w:eval(w)[0],z,bounds=(-.62,.62),max_nfev=limit,ftol=1.e-4,xtol=2.e-4)
    return convert(res.x),dict(seed=eval(z)[1],refined=eval(res.x)[1],nfev=res.nfev)


def tempo(a,drive,fork,entry,q0,stride,lo,hi):
    q,dq=(np.array(entry[k]) for k in ('q','dq'))
    p,v,n,vo=(np.array(entry[k]) for k in ('native_ball','native_incoming','normal','outgoing'))
    tm=round(entry['time']/a.model.opt.timestep)-fork*drive.micro
    k=int(np.ceil(tm/drive.micro)); last=tm-(k-1)*drive.micro
    if k<8 or not 0<last<=drive.micro:return None,None
    g=goal_path(q0,q,dq,stride,lo,hi,tm*a.model.opt.timestep,1.)[:k]
    target=lambda x:endpoint(x,p,v,n,vo,signs(entry['face']))
    return fit_shape(drive,g,last,target,REFINE)


def extend(u,base,k=None):
    if k is None:k=len(u)
    s=np.zeros((H,6));s[:k,:5]=u[:k]
    keep=min(len(base),H);s[:keep,5]=base[:keep,5]
    # Continue the bounded acquired reference ramp for a few real clocks.
    for i in range(7):s[k+i,:5]=u[k-1]*(1.-i/7.)
    return s


def nominal(a,snap,setups):
    snap.restore(a);ax=a._arm_ids[1][2]
    stride=a._joint_increments[ax]*a.control_dt/a.model.opt.timestep
    qt=a.data.ctrl[ax].copy();lo,hi=a._joint_low[ax],a._joint_high[ax]
    u=np.array([timing.targets(x['u'],qt,stride,lo,hi)[:timing.H] for x in setups])
    f=np.zeros((len(u),9)); appr=np.full((len(u),19),np.nan)
    rates,vals=Rollout(a,1).trajectories(u,MP.AIM,min(1.36,(len(u[0])-2)*MP.DT),feedback=f,approaches=appr)
    for k,(s,b,v,w,ap) in enumerate(zip(setups,rates,vals,f,appr,strict=True)):
        loss,legal,contact,sep=timing.fit_quality(v,w,ap)
        s['nominal']=dict(order=k,legal=legal,touch=contact,separated=sep,loss=loss,
             radial_m=float(w[8]) if sep else None, departure=w[2:8].tolist() if sep else None,
             closest_center_m=float(w[0]))
        # Use the exact C++-issued tape in the physical arena.
        s['u']=np.pad(b,((0,H-len(b)),(0,0)))


def calibration(a,c,r,guard,fork):
    s=prefix(a,r,c,fork);dt=a.model.opt.timestep; cut=round(r['placements']['delivered'][0]['near_contact']['time']/dt)-1-fork*round(MP.DT/dt)
    d=Drive(a); k=int(np.ceil(cut/d.micro));last=cut-(k-1)*d.micro
    orig=np.array(r['actions'][fork:]);u=orig[:k,:5]
    _,y,_=d.motion(None,u,last)
    def aim(x):
        return np.r_[145*(x[:3]-y[:3]),8*(x[3:6]-y[3:6]),.12*(x[6:9]-y[6:9]),2.2*(x[9:12]-y[9:12])],{}
    t,m=fit_shape(d,.88*u+.06*np.sin(.35*np.arange(k)[:,None]+np.arange(5)[None,:]),last,aim,18)
    baseline=replay(a,s,c,r,np.pad(orig,((0,140),(0,0))),guard)
    if not baseline['qualified']:
        raise ValueError('Both preassigned routine controls must recover original clean answer')
    patcht=np.vstack((np.c_[t,orig[:k,5]],orig[k:],np.zeros((140,6))))
    branch=replay(a,s,c,r,patcht,guard)
    changed=float(np.sqrt(np.mean((t-u)**2)))
    return dict(baseline=baseline,first=branch,changed=changed,model=m,passed=bool(branch['qualified'] and changed>.020))


def choose(rows):
    def key(r):
        v=r['nominal'];s=r['fit']['refined']
        if v['legal']:
            radius=v['radial_m'] if v['radial_m'] is not None else .10
            return 0 if radius<=RADIUS else 1,v['loss']+18*radius
        if v['touch']:
            return 2,v['loss']+.15*s['weighted_terminal_error']
        return 3,s['weighted_terminal_error']+8*v['closest_center_m']
    ordered=sorted(rows,key=key); distinct=[]; groups=set()
    for r in ordered:
        hit=r['root']; group=r['fork'],hit['face'],round(hit['depth']/.065)
        if group not in groups and all(np.max(abs(r['u']-q['u']))>1.e-7 or r['fork']!=q['fork'] for q in distinct):
            groups.add(group);distinct.append(r)
        if len(distinct)==NOMINEES:break
    # A different available signed face is useful even when none of the
    # low candidates looks nominally legal.
    if len(distinct)==NOMINEES and not any(q['nominal']['legal'] for q in distinct):
        best_face=signs(distinct[0]['root']['face'])
        alternate=next((q for q in ordered if signs(q['root']['face'])!=best_face),None)
        if all(signs(q['root']['face'])==best_face for q in distinct) and alternate is not None:
            distinct[-1]=alternate
    return distinct


def core(a,guard,reach,load,ik,c,r,case,p):
    f0,f1=case['forks']; arc,path_probe=physical_arc(a,c,r,f0); snap=prefix(a,r,c,f0)
    base=np.asarray(r['actions'][f0:]); slots=[]; progress=[]
    stock=replay(a,snap,c,r,np.pad(base,((0,120),(0,0))),guard)
    if stock['landed']:raise ValueError('Expected a true failed original control')
    rim=None
    if case['id']==12968:
        old=previous_rim(); r1=prefix(a,r,c,0)
        rim=replay(a,r1,c,r,np.pad(np.array(old['actions']),((0,100),(0,0))),guard)
        if not rim['landed'] or rim['actual']['radius']<.065:
            raise ValueError('Known physical rim benchmark did not qualify for a distinct comparison')
    hints={f:[] for f in hinge.FAMILIES}
    for label in ('unlocked +','unlocked -'):
        hints[label]=[np.array(z['q']) for z in p['historical']['local_'+('plus' if label.endswith('+') else 'minus')][:2]]
    ready=np.array(p['ready'])[:5]; hints['folded +']=[ready,ready+np.array([.75,.55,.20,-.46,1.48])]
    hints['folded -']=[ready+np.array([.17,.60,.35,-.49,-.60]),ready+np.array([-.66,.39,.25,-.37,-1.13])]
    options,diagnostics=roots(ik,reach,load,hints,arc)
    for f in (f0,f1):
        now=prefix(a,r,c,f); drive=Drive(a); ax=a._arm_ids[1][2]
        qt=a.data.ctrl[ax].copy(); stride=a._joint_increments[ax]*a.control_dt/a.model.opt.timestep
        def rank(e):
            dq=np.abs(np.array(e['q'])-qt[:5]); lead=e['time']-f*MP.DT
            margin=2.0 if e['conditional_margin'] is None else -.45*e['conditional_margin']
            return 5.*max(0.,max(dq)/3.3-lead)+.26*max(dq)+margin+.8*(not e['straight_from_home'])+3*e['pose_patch_m']
        row=[]; seen=set(); ranked=sorted(options,key=rank)
        opening=[]
        if case['id']==12968:
            anchor=[z for z in ranked if z['face']=='unlocked +' and abs(z['depth']+1.27)<.022]
            opening+=anchor[:1]
        for sign in (1,-1):opening+=next(([z] for z in ranked if signs(z['face'])==sign),[])
        for e in opening+ranked:
            k=e['face'],round(e['depth']/.053)
            if k in seen:continue
            seen.add(k)
            u,m=tempo(a,drive,f,e,qt[:5],stride[:5],a._joint_low[ax][:5],a._joint_high[ax][:5])
            if u is None:continue
            # One pinned three-clock timing sensitivity after continuous target fitting.
            for offset in (0,-1,1):
                z=extend(u,np.asarray(r['actions'][f:])); z[:,:5]=np.roll(z[:,:5],offset,axis=0)
                if offset==1:z[0,:5]=0.
                if offset==-1:z[-1,:5]=0.
                row.append(dict(fork=f,root=e,offset=offset,fit=m,u=z))
            if len(row)>=3*ROOTS_PER_START:break
        if row:
            nominal(a,now,row);slots.extend(row)
        progress.append(dict(fork=f,options=len(options),tested=len(row),nominal_legal=sum(z['nominal']['legal'] for z in row)))
    actual=[]
    for test in choose(slots):
        now=prefix(a,r,c,test['fork']); moving=test['u']; a0=replay(a,now,c,r,moving,guard)
        item={i:j for i,j in test.items() if i!='u'}; item['actual']=a0; actual.append(item)
        if a0['qualified']:
            final=replay(a,now,c,r,moving,guard)
            if a0['event_sha256']!=final['event_sha256'] or not final['qualified']:
                raise ValueError('New genuine teacher result does not exactly reproduce')
            item['distinct_native_replay_sha256']=final['event_sha256']
    return dict(arc=path_probe,root_diagnostics=diagnostics,progress=progress,stock=stock,known_rim=rim,
                nominated=actual,root_geometry=options,nominal_attempts=[{i:j for i,j in z.items() if i!='u'} for z in slots],
                passed=any(x['actual']['qualified'] for x in actual))


def run():
    timing.station.nice_required()
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['files'].items()):raise ValueError('Sealed context changed')
    d=_read(SOURCE); started=perf_counter(); book=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if book['protocol']!=_hash(PLAN):raise ValueError('Changed receipt context')
    with timing.station.enabled(cameras=False),MP.centered(p['ready']):
        a=MP.arena(width=64,height=48); cd=MP.arena(width=64,height=48,detail='cad')
        guard=CourtClearance(cd.model,articulated=True)
        try:
            reach=Reach(cd,p['ready'],p['ready']); ik=FullPose(cd); load=hinge.Loaded(a)
            for case in p['cases'][len(book['rows']):]:
                i=case['index']; c,r=d['cards'][i],d['rows'][i]; t=process_time()
                if case['role']=='routine':
                    res=calibration(a,c,r,guard,case['forks'][0])
                else:
                    if not any(x['result']['passed'] for x in book['rows'][:2]):
                        book['stop']='Both new routine control programs failed physical calibration';break
                    res=core(a,guard,reach,load,ik,c,r,case,p)
                book['rows'].append(dict(case=case,cpu_s=process_time()-t,result=res)); _write(OUT,book)
                print('TT228',c['id'],case['role'],res['passed'],round(process_time()-t,2),
                      [(x['actual']['landed'],None if x['actual']['actual'] is None else x['actual']['actual']['radius']) for x in res.get('nominated',[])],flush=True)
        finally:a.close();cd.close()
    gains=[r['case']['id'] for r in book['rows'][2:] if r['result']['passed']]
    book['wall_s']=perf_counter()-started; book['complete']=len(book['rows'])==len(p['cases']);_write(OUT,book)
    _write(SUMMARY,dict(protocol=_hash(PLAN),evidence=_hash(OUT),calibration=[r['result']['passed'] for r in book['rows'][:2]],
              clean_stock_lows=gains,physical_family=len(gains)>=2,complete=book['complete'],
              no_ordinary_new_games=True,cpu_s=sum(r['cpu_s'] for r in book['rows']),wall_s=book['wall_s'],stop=book.get('stop')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','run'))
    globals()[p.parse_args().stage]()
