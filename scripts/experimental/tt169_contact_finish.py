"""Turn an acquired contact into a return using short physical press/face contrasts."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import process_time

import numpy as np

from . import tt162_causal_gap as gap
from . import tt162_gap_policy as motion
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt36_impact_refine import Frames
from .tt44_paired_credit import State
from .tt54_training_speedups import enabled

ROOT=Path('artifacts/tt169_contact_finish')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'contact-practice.json.gz'
FIRST=gap.ROOT/'first-touch-tapes.json.gz'
LABELS=Path('artifacts/tt40-contact-effect/paired-camera.json.gz')
MP=gap.MP
DT=gap.DT
GRAV=np.array([0.,0.,-9.81])


def public_impulse(stereo,poses,onset):
    """Fit a continuous ballistic kink from stereo and encoder-derived poses.

    This detects weak failed impulses too: no downstream direction or legal
    label is required. True contact timestamps/patches never enter the fit.
    """
    when=np.array([a[0] for a in stereo]); xyz=np.array([a[1] for a in stereo]); guesses=[]
    if len(when)<6:return None
    poses={round(t/DT):p for t,p in poses}
    for i in range(3,len(when)-2):
        l,r=when[i-1],when[i]
        if not (onset+.065<l and r<onset+.48 and r-l<.058):continue
        pre=range(max(0,i-4),i);post=range(i,min(i+5,len(when)))
        ix=[*pre,*post]
        if when[i-1]-when[ix[0]]>.09 or when[ix[-1]]-when[i]>.115:continue
        for nominal in np.linspace(l+.001,r-.001,5):
            t=when[ix]-nominal; z=xyz[ix]-.5*t[:,None]**2*GRAV
            x=np.c_[np.ones(len(ix)),np.minimum(t,0.),np.maximum(t,0.)]
            f=np.linalg.lstsq(x,z,rcond=None)[0];c,vin,vout=f
            geom=poses.get(round(nominal/DT)); near=None if geom is None else np.linalg.norm(c-geom)
            if not (near is not None and near<.123 and -1.69<c[1]<-1.25 and .79<c[2]<1.38 and vin[1]<-1.2):continue
            rmse=float(np.sqrt(np.mean(np.sum((z-x@f)**2,axis=1))))
            linear=np.c_[np.ones(len(ix)),t]
            simple=np.linalg.lstsq(linear,z,rcond=None)[0]
            err=float(np.sqrt(np.mean(np.sum((z-linear@simple)**2,axis=1))))
            if rmse>.010 or err-rmse<.0016 or np.linalg.norm(vout-vin)<.38:continue
            value=rmse+.022*near-.13*(err-rmse)
            guesses.append((float(value),dict(time=float(nominal),available=float(when[ix[-1]]),center=c.tolist(),
                   incoming=vin.tolist(),outgoing=vout.tolist(),observed_displacement_mm=1000*float(near),
                   residual_mm=1000*rmse,unbroken_residual_mm=1000*err,pre_points=len(pre),post_points=len(post))))
    return min(guesses,key=lambda q:q[0])[1] if guesses else None


def donor_data(excluded):
    d=_read(LABELS); pts=[]
    for e in d['rows']:
        if e['card']['id'] in excluded:continue
        for tag,r in e['trials'].items():
            m=r['impact']
            if r['score']>0 and m is not None and m['outgoing'][1]>1.6 and m['outgoing'][2]>.55:
                pts.append(dict(id=e['card']['id'],mode=tag,incoming=m['incoming'],outgoing=m['outgoing'],center=m['center']))
    if len({r['id'] for r in pts})<3:raise ValueError('No release-independent observed paid departures')
    return pts


def target(outgoing_prior,pv,depth):
    # Nearest real earned flight *effect*, not a past control or a specified aim.
    p=np.asarray(pv[:3]);v=np.asarray(pv[3:]);when=max(0.,(-1.52-p[1])/v[1]);w=v+when*GRAV
    z=np.asarray([x['incoming'] for x in outgoing_prior]);c=np.asarray([x['center'] for x in outgoing_prior]);
    d=np.linalg.norm((z-w)/[1.,1.4,1.2],axis=1)+.45*np.abs(c[:,2]-depth)/.10
    use=np.argsort(d)[:9]; g=np.exp(-.5*d[use]**2);lab=np.asarray([outgoing_prior[i]['outgoing'] for i in use]);
    y=(g@lab)/max(1.e-7,g.sum());return y,list(map(int,use))


def objective(measured,wanted):
    if measured is None:return None
    v=np.asarray(measured['outgoing']);g=np.asarray(wanted)
    return float(np.linalg.norm((v-g)*[.7,1.,1.25])+.45*max(0.,1.4-v[1]))


def one_sided(query):
    d=_read(gap.PRACTICE); columns=[]; quality=[]
    for s in (-1.,1.):
        predictions=np.zeros((5,5)); low=np.inf
        for j in range(4):
            many=[]; weights=[]
            for row in d['rows']:
                if not row.get('available'):continue
                base=row['e']['measured']; alt=row['pair_effects'][j*2+(1 if s>0 else 0)]['measured']
                if not (base and alt and base['precontact'] and alt['precontact']):continue
                dist=np.linalg.norm((gap.feature(row)-query)/np.r_[np.full(5,.55),np.full(5,.27),np.full(5,.32),.26])/4.
                low=min(low,dist);weights.append(np.exp(-.5*(dist/.75)**2))
                many.append((np.asarray(alt['q'][:5])-base['q'][:5])/(s*gap.AMP))
            if many:predictions[:,j]=(np.asarray(weights)@np.stack(many))/(.12+sum(weights))
        columns.append(predictions);quality.append(float(low))
    return np.stack(columns),quality


def apply_response(a,W):
    return W[0]@np.minimum(a,0)+W[1]@np.maximum(a,0)


def geometry(engine,blade,ref,limits,plan,pv,q,paid):
    h=gap.horizon(pv)
    qs=motion.body_only(engine,plan,limits,h+10)
    x=np.asarray(pv); T=np.arange(max(5,h),h+10)
    poses=[blade.pose(qs[k,:5],jacobian=True) for k in T]
    flights=[motion.incoming(x,k) for k in T]
    ahead=[np.linalg.norm(b-(p+.023*n)) for b,(p,n,J,N) in zip(flights,poses,strict=True)]
    k=int(np.argmin(ahead)); clock=int(T[k]); r=qs[clock,:5]
    p,n,J,DN=poses[k]; ball=flights[k]; error=ball-p
    normal_error=float(error@n-.024); radial=error-(error@n)*n
    target_velocity,partners=target(paid,pv,ball[2]); want_in=np.asarray(pv[3:])+clock*DT*GRAV
    desired=target_velocity-want_in; desired/=max(.01,np.linalg.norm(desired))
    key=gap.feature(dict(q=q,rate=engine.rate,reference=ref,span=h));W,dist=one_sided(key)
    _,lo,hi=limits
    def feasible(d):
        return np.clip(np.clip(d,-.14,.14),np.minimum(0.,lo[:5]-plan[0][:5]),np.maximum(0.,hi[:5]-plan[0][:5]))
    def solve_face(w,axis):
        A=J@w; D=DN@w
        if axis=='press':
            a=np.vstack([A,.11*D]);b=np.r_[.72*radial+.38*normal_error*n,np.zeros(3)]
        else:
            a=np.vstack([1.35*A,.17*D]);b=np.r_[np.zeros(3),.16*(desired-n)]
        d=np.linalg.solve(a.T@a+.0019*np.eye(5),a.T@b)
        d[4]=np.clip(d[4],-.09,.09)
        return d
    mean=W.mean(0); pair={}
    for mode in ('press','face'):
        v=solve_face(mean,mode)
        for _ in range(2):
            response=np.column_stack([W[1 if d>=0 else 0,:,j] for j,d in enumerate(v)])
            v=solve_face(response,mode)
        v*=min(1.3, .175/max(.03,np.linalg.norm(v)))
        pair[mode]=v
    oldface=motion.geometric_gap(blade,r,ball)[0]
    opts={}
    for mode,v in pair.items():
        for s,label in ((-1.,'minus'),(1.,'plus')):
            m=feasible(s*v);xq=r+apply_response(m,W)
            score,normal,raw,norm=motion.geometric_gap(blade,xq,ball)
            opts[mode+'_'+label]=dict(action=m.tolist(),gap_m=float(score),predicted_radial_m=float(raw),
                                            normal_change=float(np.linalg.norm(normal-n)),axial_m=float(norm))
    return dict(clock=clock,initial_gap_m=float(oldface),initial_radial_m=float(np.linalg.norm(radial)),
                task_alignment=float(n@desired),support=dist,wanted=target_velocity.tolist(),donors=partners,options=opts)


def seal():
    if PLAN.exists():raise FileExistsError('Already sealed')
    tapes=_read(FIRST);held=_read(motion.TRIAL);proof=_read(motion.PROOF)
    if tapes['source']!=_hash(motion.TRIAL) or proof['held_archive']!=_hash(motion.TRIAL):
        raise ValueError('The literal first-contact tape is not independently verified')
    viable=[]
    for r in tapes['rows']:
        case=r['case']; label=r['active']['placements']['delivered'][case['leg']]['near_contact']
        blob=next(x for x in proof['rows'] if x['id']==case['id'] and x['arm']=='active')
        patch=min(blob['blade_contact_patches'],key=lambda e:abs(e['time']-label['time']))
        if patch['radius_mm']<78. and not blob['CAD']['penetration_samples']:
            viable.append((patch['radius_mm'],case['id'],case['leg']))
    if not viable:raise ValueError('No newly attained stock-body contact physically supports local press')
    radius,ident,leg=min(viable)
    held_cases=[r['case'] for r in held['rows'] if r['case']['touched'] and r['case']['id']!=ident]
    if {c['side'] for c in held_cases}!={'left','right'}:raise ValueError('An independent touched baseline on each wing is required')
    files=[FIRST,motion.TRIAL,motion.PROOF,LABELS,gap.PRACTICE,gap.SOURCE,gap.COURSE.OPTIC,Path('artifacts/tt36/impact-model.json')]
    _write(PLAN,dict(schema='tt169-local-press-face-from-paid-optical-effects-1',anchor=dict(id=ident,leg=leg,radius_mm=radius),
     held=held_cases,source={str(p):_hash(p) for p in files},arcs='All real starting conditions and random targets are unchanged. Replay only the acquired exact first-touch strategy as a common training reference. At one rising public phase test +/− signed attainable radial press and +/− largely position-stable face-axis innovation under normal limits. A final single signed correction uses only later public RGB-labelled departures from those probes and actual previously paid optical flight effects. No native contact time, velocity or score rank chooses an action.',
     transfer='The unchanged held actual receiver recreates each source point with its original point-start bank and complete public history. Add a single geometric correction to its live goals at the same public phase only when the practice contrast yielded a powered legal result. No previous input tape, chosen opponent draw, or private truth enters its selection.',
     preflight='If the acquired rim offers neither plausible aimed press nor useful face authority from the observed anchor then archive its limit and do not spend on a global search. No physical rate or travel bounds changed.'))
    print('TT169 sealed actual first contact',ident,radius,'held',[r['id'] for r in held_cases],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['source'].items()):raise ValueError('Literal first-touch tape or original actuator data changed')
    return p


def admitted(pv):
    return pv is not None and -1.11 < pv[1]<=-.88 and pv[4]<-1.3 and pv[5]>.25 and pv[2]>.795


def anchor(hardware,resources,collector,card,source,ref,leg):
    cam,rig,*_=resources; hardware.launch(source['shot'],card=card);hardware.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,hardware.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,gap.COURSE.OPTIC)
    ceiling=source['placements']['delivered'][leg]['far_contact']['time'];collector.bounced=False
    for j,u in enumerate(source['actions']):
        joints=hardware.joints.copy(); x=MP.observed(eye,j,cam.capture() if not j%2 else None,joints)
        collector.observe(j,eye.eye,joints,ref[j].copy())
        if j*DT>ceiling and admitted(x):
            enough=[v for v in source['events'] if v['time']<=j*DT+1.e-8]
            if digest_json(enough)!=digest_json(hardware.events):raise ValueError('Acquired first contact did not preserve its true prefix')
            return j,x,joints,State(hardware)
        hardware.exchange(u,MP.FAR_COMMAND)
    return None


def try_one(a,resources,blade,source,card,phase,at,state,e,kind,delta,clock,calibration):
    state.restore(a);a0=a.data.time;cam,rig,stride,lo,hi=resources
    rgb=Frames(rig);pose=[];moves=[]
    mark=len(a.events); cap=2*phase+4
    for j in range(132):
        t=at+j; q=a.joints.copy();ref=a.data.ctrl[a._arm_ids[1][2]].copy()
        if j<=33:
            rgb.observe(cam.capture(),t*DT,q);pose.append((t*DT,blade.pose(q[:5])[0]))
        no_change=not np.any(delta)
        if no_change and t>=len(source['actions']):break
        want=(e[t+1].copy() if t+1<len(e) else e[-1].copy())
        want[:5]+=gap.gains(j,clock)*delta
        u=np.asarray(source['actions'][t]) if no_change else gap.command(want,ref,stride,lo,hi)
        _,_,quit,lim,_=a.exchange(u,MP.FAR_COMMAND)
        moves.append(u.tolist())
        if quit or lim or a.legal_returns+a.rival_returns-1>=cap:break
    incl=a.point_placements()['delivered']; actual=incl[phase] if len(incl)>phase else None
    original=source['placements']['delivered'][phase]
    if not actual or any(digest_json(actual[k])!=digest_json(original[k]) for k in ('near_bounce','far_contact','target')):
        raise ValueError(f'Changing local approach altered purported shared input at {kind}: ' + str([k for k in ('near_bounce','far_contact','target') if not actual or digest_json(actual[k])!=digest_json(original[k])]))
    if no_change and digest_json(a.events)!=digest_json(source['events']):raise ValueError('First attained touch did not exactly replay')
    possible=public_impulse(rgb.stereo,pose,at*DT)
    if possible is None:
        # Existing frame estimator supplies real captured trajectories only.
        possible=next((z for z in rgb.estimates(calibration) if at*DT+.065<z['time']<at*DT+.48),None)
    nxt=incl[phase+1:phase+2]
    return dict(kind=kind,action=np.asarray(delta).tolist(),actual_paid=bool(actual['near_landed']),
                actual_contact=actual['near_contact'],opponent_answer=bool(nxt and nxt[0]['near_bounce']),
                optical_effect=possible,raw_frames=[[float(t),p.tolist()] for t,p,_ in rgb.stereo],
                encoder_blade=[[float(t),w.tolist()] for t,w in pose], suffix=moves,
                final_event=a.events[-1],events=a.events[mark:],placements=a.point_placements(),first_body_before_s=a0)


def choose_action(options,wanted,base_cost):
    if not options:return None
    # A physical change may be real even if initially unscored. Never use
    # a native velocity/contact or choose by the measured eventual score.
    sense={r['kind']:objective(r['optical_effect'],wanted) for r in options}
    scored=[t for t in options if sense[t['kind']] is not None]
    if not scored:return None
    rank=sorted(scored,key=lambda r:(sense[r['kind']],r['kind']))
    best=rank[0]; opposite=best['kind'].replace('plus','minus') if best['kind'].endswith('plus') else best['kind'].replace('minus','plus')
    if sense.get(opposite) is None or sense[opposite]-sense[best['kind']]<.30:
        return None
    if base_cost is not None and base_cost-sense[best['kind']]<.25:return None
    v=1.18*np.asarray(best['action'])
    if len(rank)>1 and rank[1]['kind'].split('_')[0]!=best['kind'].split('_')[0] and sense[rank[1]['kind']] - sense[best['kind']] < .65:
        v=.87*v+.28*np.asarray(rank[1]['action'])
    return dict(chosen=best['kind'],contrast=float(sense[opposite]-sense[best['kind']]),
                costs=sense,action=motion.reduce(v).tolist())


def practice():
    p=checked(); case=next(r for r in _read(FIRST)['rows'] if r['case']['id']==p['anchor']['id']);c=case['card']
    ready=_read(FIRST)['ready']; shot=case['active']; leg=p['anchor']['leg']; done=process_time()
    lab=donor_data({case['case']['id'],*[c['id'] for c in p['held']]})
    native_model=_read(Path('artifacts/tt36/impact-model.json'))['models']['60']
    with enabled(),MP.centered(ready):
        a=MP.arena();res=MP.resources(a); blade=BladeIK(a); engine=MP.OpticalClinic(body=True)
        try:
            e=gap.refs(ready,shot['actions'],*res[2:]);f=anchor(a,res,engine,c,shot,e,leg)
            if not f:
                _write(OUT,dict(plan=_hash(PLAN),success=False,stop='No public same-phase anchor for the actual attained rim.'))
                return
            at,x,q,s=f
            # This is a physical A/B training experiment around an achieved
            # reference path, not an input the transfer claimant can see.
            g=geometry(engine,blade,e[at],res[2:],e[at+1:],x,q,lab)
            base=try_one(a,res,blade,shot,c,leg,at,s,e,'literal',np.zeros(5),g['clock'],native_model)
            reason=None; all_rows=[]; learned=None; issued=None
            press=g['options']['press_plus']; face=max(np.linalg.norm(g['options'][t]['action']) for t in ('face_minus','face_plus'))
            # At a hairline edge we require modest plausible press authority
            # or actual orientation authority before any bounded probe block.
            support=g['initial_gap_m']-press['gap_m']>=.007 and press['predicted_radial_m']<=.15
            if not support and face<.030:
                reason='Local press cannot meaningfully move the actual contact toward the face, and no bounded face authority is predicted at the available phase.'
            else:
                for name,o in g['options'].items():
                    if np.linalg.norm(o['action'])<.012:continue
                    r=try_one(a,res,blade,shot,c,leg,at,s,e,name,np.array(o['action']),g['clock'],native_model)
                    all_rows.append(r)
                    print(name,r['actual_paid'],None if not r['optical_effect'] else r['optical_effect']['outgoing'],flush=True)
                learned=choose_action(all_rows,g['wanted'],objective(base['optical_effect'],g['wanted']))
                if learned is not None:
                    issued=try_one(a,res,blade,shot,c,leg,at,s,e,'learned',np.array(learned['action']),g['clock'],native_model)
            gate=bool(issued and issued['actual_paid'] and issued['opponent_answer'])
            _write(OUT,dict(plan=_hash(PLAN),anchor=at,id=c['id'],source_sha256=_hash(FIRST),
                geometry=g,base=base,practice=all_rows,learner=learned,qualification=issued,success=gate,
                stop=reason,cpu_s=process_time()-done))
            print('TT169 state',at,g['initial_gap_m'],g['initial_radial_m'],g['options'],
                  'base',base['optical_effect'],'probes',len(all_rows),'gate',gate,'stop',reason,flush=True)
        finally:
            engine.twin.close();res[0].close();a.close()


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('plan','practice'))
    seal() if a.parse_args().stage=='plan' else practice()
