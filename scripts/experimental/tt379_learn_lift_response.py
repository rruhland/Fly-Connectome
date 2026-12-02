"""One independent measured response around a real but backward rim contact."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import tt375_visual_practice as first, tt341_headless_prefix as fork
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt29_vision_replay import ArmClearance, clearance_final, mujoco
from .tt339_achieved_inverse import exact_controls
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt379_learn_lift_response')
PLAN = ROOT / 'protocol.json'
RANK = ROOT / 'measured-identification.json'
STEREO = first.stereo
DT = first.DT
LIFT = .060


def seal():
    old = _read(first.PLAN)
    p = dict(schema='tt379-measured-lift-pre-contact-identification', previous=old['seed_id'],
             leg=old['seed_leg'], held=old['protected_untouched'], paid_guard=old['paid_guard'],
             inputs={str(q): _hash(q) for q in (Path(__file__), first.PLAN, first.RESULT, STEREO.BASE,
                       first.ROOT / 'cross-axis-audit.json', first.ROOT / 'physical/p1.json.gz',
                       first.ROOT / 'physical/p1-camera.json.gz', first.ROOT / 'physical/zero.json.gz')},
             probe='Original public rejected stock candidate sequence, independently reconstruct its true issued '
                   'commands and prove exact through the contact neighborhood. Add just one smoothly introduced '
                   'positive .060 m local kinematic lift mode, maintaining a plateau through the optical phase. '
                   'This is an actually experienced response to a new compound shoulder/elbow/wrist command, not '
                   'a forecast or evaluation label. The proposed displacement need not be physically achieved.',
             learn='Using only selected public stereo plus achieved encoder-derived blade pose history, identify '
                   'the actual lifts and TT375 p1 differences from the actual backward-touch trajectory over '
                   'the complete late window. Require second singular value >=9 mm RMS and >=.10 of the first '
                   'over the combined xyz response trajectories. Compare the resulting choice to an unachieved '
                   'reference/FK geometric guess, using both 4 and 5 latest clean pre-arrival optical frames, '
                   'increasingly inboard passage of the moving blade plane, and retained normal speed. A fixed '
                   'small grid in positive fractions of the two physically sampled inputs selects at most one '
                   'new actually played blend. Unassisted baseline is the existing exact TT375 backward contact. No '
                   'changes to timing, opposition, scorer, RGB selection, physics, or exploration cap.',
             blend='Only one additional native action allowed. Require max two-fit radius <= .071 m and '
                   'improvement >= .010 m vs the measured zero anchor on both optical flight fits, appropriate '
                   'front-to-face crossing on both fits with center normal speed no worse than .12 m/s below '
                   'its corresponding actual backward-contact anchor. No extra probe or dose if the gate fails.',
             score='Physical same far release, separation and near bounce; separate actual touch, direction, '
                   'native own award and physical powered response. Test another assigned held ball and a paid '
                   'guard only after true practice own award + powered response. Role metadata and physical CAD '
                   'are never observations for the selected new movement.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError('TT379 changed after protocol seal')
    if not PLAN.exists():
        _write(PLAN, p)
    return p


def smooth(r):
    r = np.clip(r, 0., 1.)
    return r*r*(3.-2.*r)


def goals_for(ik, camera, base, ref, mix):
    """Compose relative to a live causal anchor, never an archived action."""
    g = np.asarray(base,float)
    j, *_ = first.approach(camera,g,ik)
    alt, _ = first.geometry(ik,camera,g,ref,_read(first.PLAN)['first_population'][0])
    path = g+mix[0]*(alt-g)
    # Late world lift from the estimated own geometry, with no incoming
    # state labels or actual collision frame needed to choose its phase.
    _,_,J,N = ik.pose(g[j-1,:5],jacobian=True)
    lhs = np.r_[J,.15*N,.028*np.eye(5)]
    lift = np.linalg.lstsq(lhs,np.r_[[0.,0.,LIFT],np.zeros(8)],rcond=None)[0]
    lift = np.clip(lift,-.36,.36)
    clock = np.arange(1,len(g)+1,dtype=float)
    envelope = smooth(clock / max(6,j-4)) * (1.-smooth((clock-j-4) / 7.))
    path[:,:5] += mix[1]*envelope[:,None]*lift[None,:]
    return path,dict(j=j,mode=lift.tolist(),nominal_center_mm=(J@lift*1000.).tolist(),
                     nominal_face_change=(N@lift).tolist())


def integrate(goals, reference, stride, limits):
    ref = np.asarray(reference,float).copy()
    rows=[ref.copy()]; commands=[]
    for g in goals:
        u = np.clip((np.clip(g,*limits)-ref)/stride,-.8,.8)
        ref = np.clip(ref+stride*u,*limits)
        commands.append(u); rows.append(ref.copy())
    return np.asarray(commands),np.asarray(rows)


def physical(a, info, row, mix):
    k=info['proposal']['tick']; q=info['proposal']; ik=BladeIK(a)
    ik_goals, design=goals_for(ik,q['camera'],q['rejected']['goals'],q['reference'],mix)
    stride,limits=exact_controls(a)
    base=np.asarray(q['rejected']['goals']); zero,_=integrate(base,q['reference'],stride,limits)
    # Absolute reference and generated actions come from the same known
    # live controller, not from fitting a pose tape or a time window to contact.
    early=design['j']+3
    if not np.array_equal(zero[:early],np.asarray(row['actions'][k:k+early])):
        raise ValueError('Stock anchor not the physically issued reference')
    ar_signature=fork.state(a); earlier=a.events[:]; us=[]
    p=np.asarray(q['reference']); traces=[]; clear=None
    with closing(first.OP.arena(detail='cad')) as cad_ar:
        cad=ArmClearance(cad_ar.model,tolerance=0.); shadow=mujoco.MjData(cad_ar.model)
        a.sample_clearance(True); a._cad_reader=cad,shadow
        for t in range(a.max_steps-k):
            u=np.clip((np.clip(ik_goals[t],*limits)-p)/stride,-.8,.8) if t<len(ik_goals) else np.zeros(6)
            traces.append([k+t,*a.joints.tolist(),*p.tolist()]); us.append(u.tolist())
            p=np.clip(p+stride*u,*limits)
            _,_,done,trunc,_=a.exchange(u,np.zeros(5))
            if done or trunc or a.rival_returns>=STEREO.LEG+2:
                break
        clear=clearance_final(a,cad,shadow)
    docs=a.point_placements(); by={o['leg']:o for o in docs['delivered']}; o=by[STEREO.LEG]
    identity=STEREO.old.h.arrival(a.events,o)
    if earlier!=a.events[:len(earlier)] or identity!=info['actual']['arrival'] or clear['penetration_samples']:
        raise ValueError('Inexact incoming prefix or non-clear physical CAD')
    return dict(mix=mix,design=design,anchor_exact_actions_through_controls=early,actual_start_sha256=ar_signature,
                first_differing_tick=next((k+j for j,(u,v) in enumerate(zip(us,row['actions'][k:])) if u!=v),None),
                same_actual_incoming=identity,motor_achieved=traces,issued=us,events=a.events,placements=docs,cad=clear,
                own_paid=bool(o['near_landed']),powered_answer=bool(o['near_landed'] and STEREO.LEG+1 in by),
                actual_touch_postgraded=o['near_contact'],
                commands_sha256=digest_json(row['actions'][:k]+us))


def dispatch(name):
    seal(); fork.check_worker(); src=ROOT/(name+'.json.gz')
    if src.exists(): return _read(src)
    mix=[0.,1.] if name=='lift' else _read(RANK)['selected_mix']
    if mix is None:
        raise ValueError('No second independently identified response warrants a combined movement')
    info,_,doc,c,row=STEREO.archive(); k=info['proposal']['tick']; b=perf_counter(); cpu=process_time()
    with first.DRIVER.enabled(),STEREO.stereo.stock.centered(doc['ready']),closing(first.OP.arena()) as a:
        a.launch(row['shot'],card=c); a.partner.reset(seed=c['seed'])
        for u in row['actions'][:k]: a.exchange(u,np.zeros(5))
        f=fork.state(a); receipt=_read(first.ROOT/'physical/zero.json.gz')
        if f!=receipt['actual_native_prefix_sha256']:
            raise ValueError('Different actual point prefix')
        prefix=dict(wall_s=perf_counter()-b,cpu_s=process_time()-cpu,sha256=f)
        answer,child=fork.serial_child(physical,a,info,row,mix)
    d=dict(answer,protocol_sha256=_hash(PLAN),prefix=prefix,child=child)
    _write(src,d); print('TT379 actual',name,'touch',bool(d['actual_touch_postgraded']),'paid',d['own_paid'],
                         'answered',d['powered_answer'],flush=True)
    return d


def observe(name):
    seal(); f=ROOT/(name+'.json.gz'); q=_read(f); target=ROOT/(name+'-camera.json.gz')
    if target.exists():
        d=_read(target)
        if d['physical_sha256']!=_hash(f):raise ValueError('Optical readout separated from physical commands')
        return d
    info,_,doc,c,row=STEREO.archive(); k=info['proposal']['tick']; actions=row['actions'][:k]+q['issued']
    if digest_json(actions)!=q['commands_sha256']:raise ValueError('Changed physical controls')
    got=STEREO.capture(c,row['shot'],actions,q['events'],q['placements'],doc['ready'],
                       [s for s in row['searches'] if s['tick']<k],k,k*DT+1.)
    if got['raw']['public_estimate'][:k]!=_read(STEREO.BASE)['raw']['public_estimate'][:k]:
        raise ValueError('Incorrect prior stock optics')
    q_cam=dict(got,physical_sha256=_hash(f),prior_public_parity=True)
    _write(target,q_cam); print('TT379 actually observed',name,got['selected_observer'],flush=True)
    return q_cam


def features(ik,joints):
    pairs=np.asarray([ik.pose(q[:5]) for q in joints]); return pairs[:,0],pairs[:,1]


def signed_cross(center,normal,balls,clocks):
    d=balls-center; h=np.sum(d*normal,axis=1); side=.02
    good=np.flatnonzero((h[:-1]>=side)&(h[1:]<side))
    if not len(good):return None
    k=int(good[0]); w=float((h[k]-side)/(h[k]-h[k+1])); gap=(1.-w)*d[k]+w*d[k+1]
    direction=(1.-w)*normal[k]+w*normal[k+1]; direction/=np.linalg.norm(direction)
    radial=gap-direction*np.dot(gap,direction)
    speed=float((center[k+1]-center[k])@direction/DT)
    return dict(clock=float(clocks[k]+w),radius_m=float(np.linalg.norm(radial)),speed_mps=speed,
                radial_xyz_m=radial.tolist(),bracket_clocks=[int(clocks[k]),int(clocks[k+1])])


def geometry_ensemble(raw, k, j, clocks):
    eye=STEREO.stereo.prior_echo
    photos=[p for p in raw['stereo_exposures'] if k-3 <= p['tick']<=k+j and p['point'] is not None
                                      and p['reprojection_px'] <= 1.6 ]
    if len(photos)<5:raise ValueError('Insufficient true stock-selected optical frames')
    paths=[]; inputs=[]
    for n in (4,5):
        photo=photos[-n:]; t=np.array([x['tick'] for x in photo])*DT; p=np.array([x['point'] for x in photo]); u=t-t[-1]
        a=eye.acceleration(eye.velocity(t,p)); c,v=eye.linear(u,p-.5*u[:,None]**2*a)
        h=clocks*DT-t[-1]; fit=c+h[:,None]*v+.5*h[:,None]**2*a
        e=np.linalg.norm(c+u[:,None]*v+.5*u[:,None]**2*a-p,axis=1)
        if max(e)>.009 or v[1]>=-.9:raise ValueError('Incoming optical phase invalid for lift identification')
        paths.append(fit); inputs.append(dict(clocks=[x['tick'] for x in photo], max_residual_m=float(max(e))))
    return paths,inputs


def choose(columns,flight,clocks):
    origin,lat,lift=columns
    def compare(l,h):
        c,n=(z+l*(x-z)+h*(y-z) for z,x,y in zip(origin,lat,lift,strict=True))
        n/=np.linalg.norm(n,axis=1,keepdims=True)
        return [signed_cross(c,n,ball,clocks) for ball in flight]
    o=compare(0.,0.)
    if any(x is None for x in o):return None,[],o
    options=[]
    for l in (.22,.34,.46,.58):
        for h in (.40,.60,.80,1.,1.15):
            g=compare(l,h)
            if any(x is None for x in g):continue
            rank=max(x['radius_m'] for x in g)
            passes=rank<=.071 and all(x['radius_m']<=y['radius_m']-.010 and x['speed_mps']>=y['speed_mps']-.12
                                     for x,y in zip(g,o,strict=True))
            options.append(dict(mix=[l,h],crossings=g,passes=passes,sort=[rank,abs(h)+abs(l)]))
    options.sort(key=lambda x:x['sort']); selected=next((x for x in options if x['passes']),None)
    return None if selected is None else selected['mix'],options,o


def identify():
    seal(); src=ROOT/'lift.json.gz'; obs=ROOT/'lift-camera.json.gz'; result=_read(src); oc=_read(obs)
    if oc['physical_sha256']!=_hash(src):raise ValueError('Unresolved independent measured excitation')
    z=_read(STEREO.BASE)['raw']; a=_read(first.ROOT/'physical/p1-camera.json.gz')['raw']; b=oc['raw']
    info,*_=STEREO.archive(); entry=info['proposal']; k=entry['tick']; j=result['design']['j'];
    clocks=np.arange(k+j-5,k+j+5,dtype=int)
    flight,optical=geometry_ensemble(z,k,j,clocks)
    for w in (a,b):
        prefix=lambda x:[q['point'] for q in x['stereo_exposures'] if k+4 <=q['tick']<=k+j]
        if prefix(w)!=prefix(z):raise ValueError('An early observed optical change needs separate accounting')
    with closing(first.OP.arena()) as arena:
        ik=BladeIK(arena); stride,lim=exact_controls(arena)
        views=(z,a,b); q=np.asarray([[[e for e in w['encoder_blade'][i][1:7]] for i in clocks] for w in views])
        real=[features(ik,qs) for qs in q]
        base=np.asarray(entry['rejected']['goals']); alternative,_=goals_for(ik,entry['camera'],base,entry['reference'],[1.,0.])
        lifted,_=goals_for(ik,entry['camera'],base,entry['reference'],[0.,1.])
        requested=[features(ik,integrate(g,entry['reference'],stride,lim)[1][clocks-k]) for g in (base,alternative,lifted)]
    delta=(np.asarray([r[0] for r in real[1:]])-real[0][0][None,:,:])
    singular=np.linalg.svd(delta.reshape(2,-1),compute_uv=False)/np.sqrt(len(clocks))
    rank=singular[1]>=.009 and singular[1]>=.10*singular[0]
    actual,candidates,zero=choose(real,flight,clocks); naive,ng,n0=choose(requested,flight,clocks)
    selected=actual if rank and not result['powered_answer'] else None
    d=dict(protocol_sha256=_hash(PLAN),lift_actual_sha256=_hash(src),original_optic_sha256=_hash(STEREO.BASE),
           lift_camera_sha256=_hash(obs),clocks=clocks.tolist(),incoming_public_only=optical,
           useful_independent_rank=bool(rank),trajectory_singular_m=singular.tolist(),
           achieved_columns_m=delta.tolist(),nominal_claimed_columns_m=(np.asarray([r[0] for r in requested[1:]])-requested[0][0]).tolist(),
           zero_actual_optical_geometry=zero,geometry_only_reference_baseline=n0,geometry_only_mix=naive,
           geometry_only_candidates=ng,learned_candidate_scores=candidates,selected_mix=selected,
           actual_lift_paid=result['own_paid'],actual_lift_answered=result['powered_answer'],
           actual_deflection=oc['selected_observer'])
    _write(RANK,d); print('TT379 measured singular values',singular,'advance',selected,'reference guess',naive,flush=True)
    return d


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','lift','lift-camera','identify','combined','combined-camera'))
    stage=cli.parse_args().stage
    if stage=='seal':seal()
    elif stage=='identify':identify()
    elif stage.endswith('-camera'):observe(stage.removesuffix('-camera'))
    else:dispatch(stage)
