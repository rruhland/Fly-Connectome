"""Measure achieved authority on fixed physical streams with an interval capture controller."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt273_cell_opponent as opponent
from . import tt246_receiver_audit as stock
from . import tt253_native_bounce as fast_bounce
from .tt19_view_full_game import digest_json
from .tt29_arm_clearance import ArmClearance
from .tt29_rally_physics import BallFlight, BladeIK, TABLE_TOP, NET_TOP, DRAG, mujoco
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt295_moving_capture')
SOURCE=Path('artifacts/tt287_ordinary_cell_learning/after.json.gz')
PLAN=ROOT/'protocol.json'
TT292=Path('artifacts/tt292_face_curriculum')
BODY_SOURCES=tuple(TT292/(x+'-replay.json.gz') for x in (
    'bridge-15038','ordinary-pace-3514','slow-high-12232','slow-high-13806',
    'easy-11805-frozen-availability','easy-11805-slow-high'))
CASES=((15145,1,'untouched_forward_low'),(14100,7,'touch_own_half'),(10756,0,'already_paid'))
DT=1./60.
CONTACT=.026
INTERIOR=.061
POSITION_SIGMA=.018
OUT_NORMAL,OUT_TANGENT=1.84189,.23353  # Independent own-only TT231 light-material fit.
MODES=('stock','early','postbounce')


def seal():
    if PLAN.exists():
        return checked()
    src=_read(SOURCE)
    rows=[]
    for id,leg,label in CASES:
        i=next(i for i,c in enumerate(src['cards']) if c['id']==id)
        row=src['rows'][i]
        o=row['placements']['delivered'][leg]
        if o['near_landed']!=(label=='already_paid'):
            raise ValueError('Changed original authority stream')
        rows.append(dict(id=id,leg=leg,label=label,index=i,physical_input=arrival(row['events'],o)))
    paths=(SOURCE,Path(opponent.__file__),stock.deck.prior.course.OPTIC,*BODY_SOURCES,
           Path('artifacts/tt231_other_contact/transfer.json'))
    pins={str(f):_hash(f) for f in paths if f.exists()}
    p=dict(schema='tt295-stock-moving-capture-1',docket=rows,mode=MODES,inputs=pins,
           role='Selected, known diagnostics, not a population or an outcome screen. Exactly the named physical '
                'offer from each real TT287 tape, original TT273 body, law and stock rails. Consume the recorded '
                'prefix only to initialize the common existing rally. The modified controller sees only continuous '
                'ordinary RGB, encoder secants and its own reference. No native event, case labels, future frames, '
                'certificates, prep/post teacher segments or release identity enter movement or mode switches.',
           gate='Both native diagnostic attempts use the same time-to-moving-set controller. The earliest readable '
                'mode allows a coherent fit before bounce, the later mode requires the public bounced flag. '
                'The evaluator alone selects the scoped incoming leg and may stop on the next powered legal '
                'answer, natural end or 105 controls from the first issued difference. Any no-invocation, rail, '
                'miss, non-legal contact, or unoffered answer remains in the receipt. One attempt per mode.',
           geometry='Synchronize the arm with an interval, seeking a translating paddle cross-section with '
                    'nonzero facing speed. Latest and preceding public RGB forecasts each need their own signed '
                    'crossing along the same proposed racket motion. Occupancy checks use a .061 m interior '
                    'radius leaving .015 m margin, not a single fixed receiving plane. A signed geometric '
                    'or optical departure proxy is not a native return. All issued motions are measured.')
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(PLAN,p)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
        raise ValueError('Fixed study input changed')
    return p


def body_fit():
    """Small encoder transition calibration. Actual reference and twice-differenced q only."""
    X=[];Y=[];by_case=[]
    for source in BODY_SOURCES:
        d=_read(source)
        q=d['public']
        for a,b,c in zip(q,q[1:],q[2:]):
            if not b['tick']==a['tick']+2 or not c['tick']==b['tick']+2:
                continue
            qa,qb,qc=[np.array(w['q'][:5]) for w in (a,b,c)]
            ref=np.asarray(c['ref'][:5])
            X.append(np.stack(((qb-qa)/(2*DT),ref-qb,np.ones(5))))
            Y.append((qc-qb)/(2*DT))
            by_case.append(source.name)
    x,y=np.asarray(X),np.asarray(Y)
    if len(y)<36:
        raise ValueError('Insufficient separately recorded encoder transitions')
    axes=[]
    for j in range(5):
        a=np.linalg.solve(x[:,:,j].T@x[:,:,j]+np.diag([.02,.007,.12]), x[:,:,j].T@y[:,j])
        axes.append(np.clip(a,[0.,1.,-1.1],[.96,30.,1.1]))
    model=np.asarray(axes).T
    tests={}
    for f in sorted(set(by_case)):
        i=np.asarray([k==f for k in by_case])
        a=np.array([np.linalg.solve(x[~i,:,j].T@x[~i,:,j]+np.diag([.02,.007,.12]),
                           x[~i,:,j].T@y[~i,j]) for j in range(5)]).T
        a=np.clip(a,[[0],[1],[-1.1]],[[.96],[30],[1.1]])
        tests[f]=np.quantile(abs(np.sum(x[i]*a[None],axis=1)-y[i]),.90,axis=0).tolist()
    return model,dict(coefficients=model.tolist(),motions=len(y),testing_p90_rate_error_rad_s=tests,
                      sources={str(s):_hash(s) for s in BODY_SOURCES})


def flight_at(path, eta):
    if not len(path) or eta<path[0,0] or eta>path[-1,0]:
        return None
    j=int(np.searchsorted(path[:,0],eta))
    a,b=path[max(0,j-1):j+1] if j else (path[0],path[0])
    if a[0]==b[0]:
        return a[1:7]
    if b[0]-a[0]>.012:  # no interpolation across the table contact gap
        return None
    return a[1:7]+((eta-a[0])/(b[0]-a[0]))*(b[1:7]-a[1:7])


def outbound(p,v):
    """Cheap signed flight margin, not the referee or a collision simulator."""
    vx,vy,vz=v
    if vy<=.3 or p[1]>=0:
        return -.3
    k=DRAG*np.linalg.norm(v)
    t=(-p[1])/max(.3,vy)
    t+=.5*k*t*t
    z=p[2]+vz*t-.5*9.81*t*t
    land=(vz+np.sqrt(max(0.,vz*vz+2*9.81*(p[2]-TABLE_TOP))))/9.81
    d=land/(1+.5*k*land)
    x,y=p[:2]+v[:2]*d
    return float(min(z-NET_TOP,.725-abs(x),y-.075,1.29-y))


def impulse(v, blade, n):
    rel=blade-v
    norm=(rel@n)*n
    return v+OUT_NORMAL*norm+OUT_TANGENT*(rel-norm)


def lookup(path1,path2,t,delta,n,center,speed):
    """Same translating disk must capture both flights at potentially different times."""
    crossed=[]
    for path,offset in ((path1,0.),(path2,delta)):
        points=[]
        for dt in np.linspace(-.0417,.0417,11):
            x=flight_at(path,t+dt+offset)
            if x is None:
                continue
            ball,v=x[:3],x[3:6]
            d=ball-center-speed*dt*n
            g=float(d@n)-CONTACT
            points.append((dt,g,d,ball,v))
        match=None
        for a,b in zip(points,points[1:]):
            if b[0]-a[0]>.012 or not (a[1]>=0>b[1]):
                continue
            f=a[1]/(a[1]-b[1]);d=a[2]+f*(b[2]-a[2])
            ball=a[3]+f*(b[3]-a[3]);v=a[4]+f*(b[4]-a[4])
            radial=float(np.linalg.norm(d-(d@n)*n))
            match=dict(dt=float(a[0]+f*(b[0]-a[0])), radial=radial,
                       inward=float((speed*n-v)@n),out_margin=outbound(ball,impulse(v,speed*n,n)))
            break
        if match is None:
            return None
        crossed.append(match)
    return crossed


class Capture:
    """Use observed mobility to choose and continuously track a moving capture interval."""
    def __init__(self,arena,stride,lo,hi,model,after=False,authority=False):
        self.ik=BladeIK(arena);self.flight=BallFlight(arena)
        self.stride,self.lo,self.hi,self.model=stride,lo,hi,model
        self.after=after
        self.authority=authority
        self.previous=None
        self.plan=None
        self.last_kick=-999
        self.candidates=[]
        self.time=[]

    def optical(self,tick,x,eye):
        if x is None or x[4]>=-1 or x[1]>.42:
            return None
        b=bool(eye.eye.latest.bounced)
        if self.after and not b:
            return None
        spin=getattr(eye.eye.filter,'rotation',lambda t:np.zeros(3))(tick*DT)
        return self.flight.path(x[:3],x[3:6],spin,1,bounced=b,horizon=.65)

    def choose(self,tick,path,previous,q,dq,ref):
        old_tick,old=previous
        dt=(tick-old_tick)*DT
        if dt not in (2*DT,4*DT):
            return None
        c,n,J,Jn=self.ik.pose(q[:5],jacobian=True)
        A,B,C=self.model
        qa=q[:5];dqa=dq[:5]
        # Three to four independently placed depth intervals. No recorded received plane.
        depths=np.unique(np.round(np.clip(c[1]+np.array([+.18,+.06,-.06,-.18]),-1.82,-.92),3))
        options=[]
        for depth in depths:
            k=int(np.argmin(abs(path[:,2]-depth))) if len(path) else 0
            if not len(path) or abs(path[k,2]-depth)>.028:
                continue
            t=float(path[k,0])
            if not .054<=t<=.52:
                continue
            a=path[k,1:7];b=flight_at(old,t+dt)
            if b is None or np.linalg.norm(a[:3]-b[:3])>.036:
                continue
            ball,v=np.split((a+b)*.5,2)
            # Broad return to mid-far table, using speed, face normal and joint response
            # jointly. This nominal seed isn't screened on private true bounces.
            vy=3.65
            travel=(-ball[1]+.49)/vy
            outgoing=np.array([-ball[0]/travel,vy,(TABLE_TOP-ball[2]+4.905*travel*travel)/travel])
            normal=outgoing-v; normal/=np.linalg.norm(normal)
            speed=float(np.clip((outgoing-v)@normal/OUT_NORMAL + v@normal,.13,1.25))
            center=ball-CONTACT*normal
            qtarget, kin=self.ik.fit(center,normal,qa)
            actual,face,linear,facing=kin
            # Measured rate/position feedback model. 'Need' is tested time for this
            # particular branch, not an upper reachable-set certificate.
            travel_joint=np.maximum(0.,abs(qtarget-qa)-np.sign(qtarget-qa)*dqa*.032)
            rates=np.minimum(5.2,np.maximum(1.15,B*self.stride[:5]*5.2))
            need=float(np.max(travel_joint/rates)+.021)
            rv=np.r_[speed*face,np.zeros(3)]
            jac=np.r_[linear,.105*facing]
            qd=jac.T@np.linalg.solve(jac@jac.T+.030**2*np.eye(6),rv)
            qd=np.clip(qd,-rates,rates)
            speed_fit=float((linear@qd)@face)
            tubes=lookup(path,old,t,dt,face,actual,speed_fit)
            if tubes is None:
                continue
            rad=max(w['radial'] for w in tubes)
            depart=min(w['out_margin'] for w in tubes)
            # An uncertainty reserve plus a time and an outbound margin are exposed
            # separately. No nominal native-legal gate whose rejection hides a shot.
            travel_penalty=max(0.,need-t)
            merit=rad+.16*np.linalg.norm(face-normal)+.4*travel_penalty+max(0.,-.10-depart)*.25
            opts=dict(tick=tick,eta=t,abs_time=tick*DT+t,depth=float(depth),q=qtarget.tolist(),
                      qvelocity=qd.tolist(),time_to_set_s=need,time_slack_s=t-need,
                      modeled_radial_margin_m=INTERIOR-rad,modeled_departure_margin_m=depart,
                      face_error=float(np.linalg.norm(face-normal)), center=actual.tolist(),normal=face.tolist(),
                      speed=speed_fit,predicted_crossing_offsets=tubes,merit=float(merit))
            options.append(opts)
        if not options:
            return None
        best=min(options,key=lambda v:(v['merit'],v['eta']))
        self.candidates.append(dict(tick=tick,count=len(options),best=best))
        if best['merit']>.15 and not self.authority:
            return None
        return best

    def action(self,tick,x,eye,q,dq,ref):
        start=perf_counter()
        if x is not None and x[4]>1. and tick-self.last_kick>=5:
            self.plan=None
        if tick%2==0:
            p=self.optical(tick,x,eye)
            if p is not None:
                if self.previous is not None:
                    cand=self.choose(tick,p,self.previous,q,dq,ref)
                    # Hysteresis keeps growing useful authority as measurements arrive.
                    if cand is not None and (self.plan is None or
                            cand['eta']<.14 or abs(cand['abs_time']-self.plan['abs_time'])<.07):
                        self.plan=cand
                        self.last_kick=tick
                self.previous=(tick,p)
        if self.plan is None or tick*DT-self.plan['abs_time']>.07:
            ans=None
        else:
            npq=np.asarray(self.plan['q']); qf=np.asarray(self.plan['qvelocity'])
            eta=max(.0,self.plan['abs_time']-tick*DT)
            # Continuous feedback with a moving final pose, not rates replayed or
            # a pulse. Achieved state supplies the initial rate at every control.
            A,B,C=self.model
            t=max(.055,eta)
            left=npq-q[:5]
            desired=np.clip(1.45*left/t-.42*qf, -4.7,4.7) if eta>.087 else (
                qf + np.clip((npq-q[:5]-eta*qf)*10.,-3.3,3.3))
            target=q[:5]+np.clip((desired-A*dq[:5]-C)/B,-.38,.38)
            ans=np.zeros(6)
            ans[:5]=np.clip((np.clip(target,self.lo[:5],self.hi[:5])-ref[:5])/self.stride[:5],-.8,.8)
        self.time.append(perf_counter()-start)
        return ans


def summarize_crossing(samples,offer,*,margin=INTERIOR):
    """Evaluate achieved disk and incoming ball; stop at contact to avoid posthit leakage."""
    far=offer['far_contact']['time']; bounce=offer['near_bounce']['time']
    hit=offer['near_contact']
    end=hit['time'] if hit else np.inf
    x=np.asarray([v for v in samples if bounce<=v[0]<=end+1e-8 and v[2]>-1.9
                  and v[3]>TABLE_TOP and v[5]<-.2])
    if len(x)<2:
        return None
    p=x[:,1:4];v=x[:,4:7];c=x[:,7:10];n=x[:,10:13]
    n=n*np.where(n[:,1:2]<0.,-1.,1.)
    d=p-c
    axial=np.einsum('ij,ij->i',d,n)
    rad=np.linalg.norm(d-axial[:,None]*n,axis=1)
    gap=axial-CONTACT
    close=np.hypot(np.maximum(0,abs(axial)-.006),np.maximum(0,rad-.076))-.020
    sat=(np.abs(gap)<=POSITION_SIGMA)&(rad<=margin)
    windows=[]
    for i in np.flatnonzero(sat):
        if not windows or x[i,0]-windows[-1][-1]>.005:
            windows.append([float(x[i,0]),float(x[i,0])])
        else:
            windows[-1][-1]=float(x[i,0])
    crossings=[]
    for i in np.flatnonzero((gap[1:]<0)&(gap[:-1]>=0)):
        f=gap[i]/(gap[i]-gap[i+1])
        t=x[i,0]+f*(x[i+1,0]-x[i,0]); r=rad[i]+f*(rad[i+1]-rad[i])
        vel=(c[i+1]-c[i])/(x[i+1,0]-x[i,0])
        crossings.append(dict(t=float(t),radial=float(r),margin=float(margin-r),
                              forward=float(vel[1]),normal_speed=float(vel@n[i]),
                              relative_normal=float((vel-v[i])@n[i]),
                              optical_law_departure_margin=outbound(p[i],impulse(v[i],vel,n[i]))))
    i=np.argmin(close); j=np.argmin(np.maximum(abs(gap)-POSITION_SIGMA,rad-margin))
    return dict(best_disk_gap_m=float(close[i]),best_disk_s=float(x[i,0]),
                closest_interval_proxy=dict(time_s=float(x[j,0]),radius_m=float(rad[j]),
                                            front_plane_gap_m=float(gap[j])),
                crossings=crossings, interior_intervals_s=windows,
                sample_interval_s=[float(x[0,0]),float(x[-1,0])],
                peak_observed_blade_speed_mps=float(np.linalg.norm(np.diff(c,axis=0)/np.diff(x[:,0,None],axis=0),axis=1).max()))


def run_case(spec,mode,doc,body):
    i=spec['index'];c=doc['cards'][i];r=doc['rows'][i]; leg=spec['leg']
    o=r['placements']['delivered'][leg]
    far=o['far_contact']['time']
    beginning=next(e['time'] for e in r['events'] if e.get('collider')=='rival_racket'
                   and far<=e['time']<o['near_bounce']['time'])
    with stock.centered(doc['ready']),fast_bounce.enabled(),closing(opponent.arena()) as a,closing(opponent.arena(detail='cad')) as cad:
        cam,rig,stride,lo,hi=stock.resources(a);optic=stock.Vision(rig,DT,raw=True)
        optic.eye=stock.LearnedOptics(optic.eye,stock.deck.prior.course.OPTIC)
        a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
        a.sample_clearance(True);a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
        blade=a.model.geom('learner_racket').id
        ctrl=a._arm_ids[1][2]; native=a._contacts
        micro=[];public=[];commands=[]; first=None
        servo=Capture(a,stride,lo,hi,body,after=mode=='postbounce',authority=mode=='authority')
        def sample(incoming):
            native(incoming)
            now=float(a.data.time)
            if beginning<=now and a.rival_returns in (leg,leg+1):
                pp=a.data.geom_xpos[blade];nn=a.data.geom_xmat[blade].reshape(3,3)[:,2]
                micro.append([now,*a.ball.tolist(),*a.velocity.tolist(),*pp.tolist(),*nn.tolist(),*a.joints.tolist()])
        prior_q=a.joints.copy()
        with closing(cam),patch.object(a,'_contacts',sample):
            for tick in range(len(r['actions']) if mode=='stock' else max(len(r['actions']),int(beginning/DT)+130)):
                q=a.joints.copy();ref=a.data.ctrl[ctrl].copy();dq=(q-prior_q)/DT;prior_q=q
                # All observation samples before the fork are genuine original RGB.
                x=stock.observed(optic,tick,cam.capture() if tick%2==0 and (tick*DT>beginning-.75) else None,q)
                u=np.asarray(r['actions'][tick]) if tick<len(r['actions']) and first is None else np.zeros(6)
                if tick*DT>=beginning and mode!='stock':
                    uu=servo.action(tick,x,optic,q,dq,ref)
                    if uu is not None:
                        if first is None:
                            if tick>=len(r['actions']):
                                raise ValueError('No comparison prefix to begin a changed command')
                            first=tick
                        u=uu
                if tick*DT>=beginning-.035 and (not tick%2 or first==tick):
                    public.append(dict(tick=tick,pv=None if x is None else x.tolist(),q=q.tolist(),dq=dq.tolist(),
                         reference=ref.tolist(),command=u.tolist(),bounced=bool(optic.eye.latest and optic.eye.latest.bounced)))
                commands.append(u.tolist())
                _,_,ended,capped,_=a.exchange(u,stock.FAR_COMMAND)
                if mode!='stock' and (ended or capped or a.rival_returns>=leg+2 or first is not None and tick-first>=105):
                    break
        positions=a.point_placements(); expected=o
        if len(positions['delivered'])<=leg:
            raise ValueError('Changed approach did not preserve a legal offer')
        new=positions['delivered'][leg]
        if arrival(a.events,new)!=spec['physical_input']:
            raise ValueError('Changed approach did not preserve the exact ball through the legal bounce')
        if mode=='stock' and (digest_json(a.events)!=digest_json(r['events']) or
                              digest_json(positions)!=digest_json(r['placements'])):
            raise ValueError('Archived stock replay diverged')
        if first is not None:
            pre=[ev for ev in a.events if ev['time']<=DT*first+1e-9]
            oldpre=[ev for ev in r['events'] if ev['time']<=DT*first+1e-9]
            if digest_json(pre)!=digest_json(oldpre) or commands[:first]!=r['actions'][:first]:
                raise ValueError('Physical prefix diverged before the controller change')
        clearance=a.clearance_result()
        tail=next((e for e in a.events if new['near_contact'] and e.get('collider')=='learner_racket'
                   and e['time']>=new['near_contact']['time']),None)
        return dict(spec=spec,mode=mode,first_authority=first,same_incoming=True,
                    near_touch=new['near_contact'],paid=new['near_landed'],
                    powered_reply=len(positions['delivered'])>leg+1,finish=next((e.get('reason') for e in reversed(a.events)
                        if e['kind'] in ('point','let','timeout')),None),
                    departure=tail,closure=summarize_crossing(micro,new),
                    stock_matches_all_actions=commands==r['actions'],
                    possible_plans=servo.candidates, compute_p95_ms=float(1000*np.quantile(servo.time,.95)) if servo.time else None,
                    clearance=clearance,motor=a.motor_audit(),controls=commands,public=public,
                    samples=micro,events=a.events,placements=positions)


def run():
    p=seal();doc=_read(SOURCE);model,fit=body_fit()
    _write(ROOT/'motor-fit.json',fit)
    rows=[]
    for spec in p['docket']:
        for mode in MODES:
            path=ROOT/f'{spec["id"]}-{mode}.json.gz'
            if path.exists():
                out=_read(path)
                if out['spec']!=spec or out['mode']!=mode or out['plan']!=_hash(PLAN):
                    raise ValueError('Received experiment receipt differs')
            else:
                out=run_case(spec,mode,doc,model)
                out['plan']=_hash(PLAN)
                _write(path,out)
            rows.append({k:v for k,v in out.items() if k not in ('controls','public','samples','events','placements','possible_plans')})
            rows[-1]['plans']=len(out['possible_plans'])
            rows[-1]['first_plan']=next((v['best'] for v in out['possible_plans']
                                       if v['tick']==out['first_authority']),None)
            print(spec['id'],mode,out['first_authority'],bool(out['near_touch']),out['paid'],out['powered_reply'],
                  None if out['closure'] is None else round(1000*out['closure']['best_disk_gap_m'],1),
                  'CAD',out['clearance']['penetration_samples'],flush=True)
    _write(ROOT/'results.json',dict(plan=_hash(PLAN),comparisons=rows))


def measured_changes(stock_doc,probe):
    old=np.asarray(stock_doc['samples']);new=np.asarray(probe['samples'])
    begin=probe['first_authority']
    if begin is None:
        return None
    old_clock={round(480*x[0]):x for x in old}
    best=stock_doc['closure']['best_disk_s']
    a=max((x for x in new if x[0]<=best and round(480*x[0]) in old_clock),key=lambda x:x[0])
    b=old_clock[round(480*a[0])]
    displacement=a[7:10]-b[7:10]
    return dict(common_s=float(a[0]),authority_to_common_ms=float(1000*(a[0]-begin*DT)),
                blade_difference_m=displacement.tolist(),
                relative_orientation_rad=float(np.arccos(np.clip(abs(a[10:13]@b[10:13]),0.,1.))),
                encoder_difference_rad=(a[13:18]-b[13:18]).tolist())


def authority():
    p=checked();doc=_read(SOURCE);model,_=body_fit()
    assign=ROOT/'authority-protocol.json'
    d=dict(schema='tt295-separate-physical-authority-probe', main=_hash(PLAN),
           cases=[r for r in p['docket'] if r['label']!='already_paid'],
           rule='Scope added after the first planned arm abstained. Each diagnostic failure gets a single realized probe. '
                'Only the calibrated capture merit cutoff is disabled, even if it predicts a bad departure. The '
                'same generic controller, limits, optical coherence rule, target selection and command law are '
                'unchanged. No retries, randomized motor samples, hand-tuning or new launch. This measures '
                'physical motion authority and is not an eligible deployment or independent holdout.')
    if assign.exists() and _read(assign)!=d:
        raise ValueError('Target roster of added authority-only assay changed')
    if not assign.exists():
        _write(assign,d)
    rows=[]
    for spec in d['cases']:
        baseline=_read(ROOT/f'{spec["id"]}-stock.json.gz')
        path=ROOT/f'{spec["id"]}-authority.json.gz'
        if path.exists():
            trial=_read(path)
            if trial['plan']!=_hash(assign):
                raise ValueError('Authority probe switched assignments')
        else:
            trial=run_case(spec,'authority',doc,model)
            trial['plan']=_hash(assign)
            trial['measured_change']=measured_changes(baseline,trial)
            _write(path,trial)
        r={k:v for k,v in trial.items() if k not in ('controls','public','samples','events','placements','possible_plans')}
        r['first_plan']=next((x['best'] for x in trial['possible_plans'] if x['tick']==trial['first_authority']),None)
        rows.append(r)
        print('authority',spec['id'],r['first_authority'],bool(r['near_touch']),r['paid'],
              r['powered_reply'],r['measured_change'],flush=True)
    _write(ROOT/'authority-results.json',dict(plan=_hash(assign),comparisons=rows))


def verify():
    p=checked();doc=_read(SOURCE); out={}
    modes={15145:('authority',),14100:('authority',),10756:('early','postbounce')}
    for spec in p['docket']:
        id=spec['id']; leg=spec['leg'];i=spec['index'];c=doc['cards'][i];r=doc['rows'][i]
        for role in modes[id]:
            f=ROOT/f'{id}-{role}.json.gz'; rec=_read(f); near=rec['near_touch'];force=[]
            with stock.centered(doc['ready']),fast_bounce.enabled(),closing(opponent.arena()) as a,closing(opponent.arena(detail='cad')) as cad:
                a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
                a.sample_clearance(True);a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
                blade=a.model.geom('learner_racket').id;ball=a.model.geom('ball').id;native=a._contacts
                def measure(incoming):
                    native(incoming)
                    if near is None or not near['time']-.008<=a.data.time<=near['time']+.024:
                        return
                    center=a.data.geom_xpos[blade]; normal=a.data.geom_xmat[blade].reshape(3,3)[:,2]
                    for j,k in enumerate(a.data.contact):
                        if k.efc_address<0 or set(k.geom)!={blade,ball}:
                            continue
                        f=np.zeros(6);mujoco.mj_contactForce(a.model,a.data,j,f)
                        d=k.pos-center
                        force.append([float(f[0]),float(abs(k.frame[:3]@normal)),float(np.linalg.norm(d-(d@normal)*normal))])
                with patch.object(a,'_contacts',measure):
                    for u in rec['controls']:
                        a.exchange(u,stock.FAR_COMMAND)
                    if digest_json([a.events,a.point_placements()])!=digest_json([rec['events'],rec['placements']]):
                        raise ValueError('Independent issued authority tape did not reproduce')
                    # One separate, passive continuation of the already struck far ball.
                    # This never modifies the sealed diagnostic or affects its earlier score.
                    extension=[]
                    if id==10756 and role=='early' and rec['paid'] and not rec['powered_reply']:
                        if not any(e['kind']=='contact' and e.get('side')==-1 and e['time']>near['time'] for e in a.events):
                            raise ValueError('Only an already struck far ball may justify a passive answer audit')
                        for _ in range(75):
                            u=np.zeros(6);extension.append(u.tolist())
                            _,_,ended,capped,_=a.exchange(u,stock.FAR_COMMAND)
                            if ended or capped or a.rival_returns>=leg+2:
                                break
                actual=a.point_placements()['delivered']
                checks=a.clearance_result()
                if checks['penetration_samples'] or checks['samples']<=0:
                    raise ValueError('Physical modified continuation is not independently CAD clear')
                weights=np.asarray(force)
                stats=(dict(alignment=float(np.average(weights[:,1],weights=weights[:,0])),
                            patch_radius_m=float(np.average(weights[:,2],weights=weights[:,0])))
                       if len(weights) and weights[:,0].sum()>0 else None)
                out[f'{id}-{role}']=dict(tape_sha256=_hash(f),commands=len(rec['controls']),
                    replayed_event_sha256=digest_json(rec['events']),force_weighted=stats,clearance=checks,
                    passive_extension_controls=len(extension),passive_extension_events=a.events[len(rec['events']):],
                    next_powered_legal_delivery=None if len(actual)<=leg+1 else actual[leg+1])
    _write(ROOT/'native-proof.json',dict(protocol=_hash(PLAN),proofs=out))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','run','authority','verify'))
    {'seal':seal,'run':run,'authority':authority,'verify':verify}[cli.parse_args().stage]()
