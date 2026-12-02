"""Small derivative-free population of actually executed new near-arm movements."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import perf_counter,process_time

import numpy as np

from . import tt375_stereo_practice as stereo,tt341_headless_prefix as fork
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt29_vision import VERTICAL,flight_terms
from .tt29_vision_replay import ArmClearance,clearance_final,mujoco
from .tt339_achieved_inverse import exact_controls
from .tt4_transfer_trial import _hash,_read,_write

ROOT=stereo.ROOT
PLAN=ROOT/'practice-protocol.json'
RESULT=ROOT/'practice-results.json'
DT=stereo.DT
DRIVER=stereo.old.h.old.base.native.driver
OP=stereo.old.h.OP
FIRST=((2.,.95,.035),(2.,1.3,.060),(0.,1.10,.060),(-1.,1.10,.043))
PITCH_NORM=.16
REFERENCE_CORE=.045
READOUT_BOUND=.35
HELD=(5612,6)
PAID=(11100,6)


def seal():
    p=stereo.seal();r,f,_,_,_=stereo.archive();base=_read(stereo.BASE)
    if (base['sensor_protocol_sha256']!=_hash(stereo.PLAN) or base['source_archived_tape_sha256']!=_hash(f)
            or not base['original_search_camera_match'] or not base['original_search_q_match']):
        raise ValueError('Physically bad stock stem or inexact public acquisition')
    roster=_read(stereo.old.PLAN)
    held=next(o for o in roster['untouched_candidates_not_selected'] if (o['id'],o['leg'])==HELD)
    paid=next(o for o in roster['cases'] if (o['id'],o['leg'])==PAID)
    x=dict(schema='tt375-measured-optical-direct-motion-acquisition',seed_id=stereo.ID,seed_leg=stereo.LEG,
           start_public_search_clock=r['proposal']['tick'],protected_untouched=held,paid_guard=paid,
           first_population=[dict(id=f'p{i+1}',pace_offset_clocks=d,center_scale=c,drive_displacement_m=w)
                             for i,(d,c,w) in enumerate(FIRST)],
           pins={str(f):_hash(f) for f in (Path(__file__),stereo.PLAN,stereo.BASE,f,stereo.old.PLAN,
                       stereo.old.ROOT/'results.json',stereo.old.STOCK,Path(stereo.old.__file__),stereo.stereo.OPTIC)},
           practice='Same true ordinary incoming with exact previous signed commands from TT369 real return failure. '
                    'Use a bounded small population of actually different absolute joint reference trajectories around '
                    'the one real contact seed. Directions rederive from currently public ball motion & own static '
                    'kinematic geometry: move toward the trajectory through the signed front plane and superpose a '
                    'continuous outward launch displacement ramp, plus a modest time warp. No native predictor approves '
                    'or scores the movement. Repeatable exact-state simulator training is a scaffold, not held skill.',
           learning='Physically issued commands and initially causal camera/encoder observations only shape the search. '
                    'Read actual selected stereo after each branch. Independent legal near award plus physical powered answer '
                    'is the only success. Use actual signed optical outgoing and close geometry to rank fails. At most '
                    'two new interpolated or modest extrapolated branches only if a visually clear actual improvement exists. '
                    'If no sufficiently forward or better physical response exists, keep all failures and stop. This is '
                    'not an antithetic sparse score gradient (TT318), a private contact-state repair (TT48), or a fixed '
                    'single-coordinate pitch secant (TT357). Nothing changes the physical referee.',
           transferred='On a new target only, trigger from current user-visible camera state and normal public stock weak '
                       'search (none legal, at least one considered contact). Pick the same public candidate rule as TT369 '
                       'then apply frozen learned coefficients relative to its own predicted receive and own geometry. No '
                       'release ID, elapsed archived contact time, native ball state or case-specific motor tape in policy. '
                       'Do not harm a legally accepted stock option. Stop without held action if no true practice payoff.')
    if not x['pins'] or base['selected_observer'] is None:raise ValueError('Optical effect of the real starter is unresolved')
    if PLAN.exists() and _read(PLAN)!=x:raise ValueError('Acquisition population or critical proof changed')
    if not PLAN.exists():_write(PLAN,x)
    print('TT375 seed effect',base['selected_observer']['outbound'],'first four',x['first_population'],flush=True)
    return x


def approach(x,g,ik):
    """Bounded generic local body directions, no scored forecast or true ball."""
    fit=np.asarray(x);start,vel=fit[:3],fit[3:];d=.133*np.clip(np.linalg.norm(vel),2.5,12.)
    # Practical short receive at the stock blade depth. Keep the ball-moving
    # intercept drive outside the native simulator.
    eta=max(.085,min(.34,(-1.49-start[1])/min(-.9,vel[1])))
    j=min(max(6,int(round(eta/DT))),len(g)-5)
    tr,fall=flight_terms(j*DT,d);p=start+tr*vel+fall*VERTICAL
    center,n,J,N=ik.pose(np.asarray(g[j-1])[:5],jacobian=True)
    r=p-center
    # Solve the two body directions separately. Keep the correction within
    # the face plane and the acceleration mode mainly forward.
    inplane=r-n*(n@r);inplane*=min(1.,.097/max(1.e-9,np.linalg.norm(inplane)))
    A=np.r_[J,PITCH_NORM*N,REFERENCE_CORE*np.eye(5)]
    def map_(world):return np.linalg.lstsq(A,np.r_[world,np.zeros(8)],rcond=None)[0]
    forward=np.array([0.,1.,0.]);normal=.70*forward+.30*n
    return j,np.clip(map_(inplane),-.42,.42),map_(normal),dict(target_optical=p.tolist(),expected_blade=center.tolist(),
              phase_clocks=j,predicted_in_plane_offset_m=inplane.tolist(),stock_face=n.tolist())


def geometry(ik,camera,goal,reference,parameters):
    g=np.asarray(goal,float);q0=np.asarray(reference,float)
    j,axis,drive,note=approach(camera,g,ik)
    ticks=np.arange(1,len(g)+1,dtype=float)
    eased=np.clip(ticks/j,0.,1.);eased=eased*eased*(3.-2.*eased)
    h=np.clip((ticks-(j-9))/6.,0.,1.);h=h*h*(3.-2.*h)
    rate=np.clip((ticks-j)/4.,-1.,1.)*h
    warp=ticks+parameters['pace_offset_clocks']*np.clip(ticks/4.,0.,1.)
    vals=np.vstack([q0,g]);series=np.column_stack([np.interp(warp,np.arange(len(vals)),vals[:,a]) for a in range(6)])
    series[:,:5]+=eased[:,None]*axis[None,:]*parameters['center_scale']
    series[:,:5]+=rate[:,None]*drive[None,:]*parameters['drive_displacement_m']
    now=dict(note,mode_center=axis.tolist(),mode_launch=drive.tolist(),parameter=parameters)
    return np.ascontiguousarray(series),now


def drive(a,what,info,row):
    k=info['proposal']['tick'];axes=a._arm_ids[1][2];stride,lim=exact_controls(a);ref=a.data.ctrl[axes].copy()
    initial=fork.state(a);original=a.events[:];issued=[];rates=[]
    geometry_note={}
    if what is not None:
        j=BladeIK(a);targets,geometry_note=geometry(j,info['proposal']['camera'],info['proposal']['rejected']['goals'],ref,what)
    safe=None
    with closing(OP.arena(detail='cad')) as g:
        cad=ArmClearance(g.model,tolerance=0.);shadow=mujoco.MjData(g.model)
        a.sample_clearance(True);a._cad_reader=cad,shadow
        for t in range(a.max_steps-k):
            j=k+t
            if what is None:
                if j==len(row['actions']):break
                u=np.asarray(row['actions'][j])
            else:u=(np.clip((np.clip(targets[t],*lim)-ref)/stride,-.8,.8) if t<len(targets) else np.zeros(6))
            ref=np.clip(ref+stride*u,*lim);q=a.joints.copy()
            _,_,done,trunc,_=a.exchange(u,np.zeros(5));issued.append(u.tolist());rates.append([j,*q.tolist()])
            if done or trunc or (what is not None and a.rival_returns>=stereo.LEG+2):break
        safe=clearance_final(a,cad,shadow)
    past=a.point_placements();x={v['leg']:v for v in past['delivered']};o=x.get(stereo.LEG)
    identity=stereo.old.h.arrival(a.events,o) if o else None
    if original!=a.events[:len(original)] or identity!=info['actual']['arrival'] or safe['penetration_samples']:
        raise ValueError('Training changed the prior same ball or violated detailed CAD')
    if what is None:
        ev_same=digest_json(a.events)==digest_json(row['events'])
        pl_same=digest_json(past)==digest_json(row['placements'])
        if not (ev_same and pl_same):
            dv=next(((j,x,y) for j,(x,y) in enumerate(zip(a.events,row['events'])) if digest_json(x)!=digest_json(y)),None)
            raise ValueError(f'Zero is not the exact physical touch fault ({ev_same=}, {pl_same=}, {len(issued)=}, {dv=})')
    return dict(parameter=what,decision_geometry_public_only=geometry_note,cad=safe,actual_native_prefix_sha256=initial,
                actual_incoming=identity,events=a.events,placements=past,own_paid=bool(o and o['near_landed']),
                powered_answer=bool(o and o['near_landed'] and stereo.LEG+1 in x),
                actual_touch_for_audit=o and o['near_contact'],issued_suffix=issued,encoder_suffix=rates,
                physical_commands_sha256=digest_json(row['actions'][:k]+issued))


def native(what):
    fork.check_worker();p=seal();info,f,doc,c,row=stereo.archive();k=p['start_public_search_clock']
    root=ROOT/'physical';root.mkdir(exist_ok=True)
    names=[(w if w else None,(w or {'id':'zero'})['id']) for w in what]
    if all((root/(s+'.json.gz')).exists() for _,s in names):return
    b,cpu=perf_counter(),process_time();zero=_read(stereo.BASE)
    with DRIVER.enabled(),stereo.stereo.stock.centered(doc['ready']),closing(OP.arena()) as a:
        a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed']);far=np.zeros(5)
        for u in row['actions'][:k]:a.exchange(u,far)
        qgap=float(np.max(abs(a.joints-np.asarray(info['proposal']['joints']))))
        refgap=float(np.max(abs(a.data.ctrl[a._arm_ids[1][2]]-np.asarray(info['proposal']['reference']))))
        if qgap or refgap>2.e-12:
            raise ValueError(f'Did not restore exact public seed boundary ({qgap=}, {refgap=})')
        parent=fork.state(a);prefix=dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-b,
                    absolute_encoder_difference_rad=qgap,absolute_goal_reference_difference_rad=refgap)
        for w,s in names:
            target=root/(s+'.json.gz')
            if target.exists():continue
            out,cl=fork.serial_child(drive,a,w,info,row)
            if parent!=fork.state(a) or parent!=out['actual_native_prefix_sha256']:
                raise ValueError('Candidate did not use same attained arm start')
            _write(target,dict(out,protocol_sha256=_hash(PLAN),shared_prefix=prefix,child=cl,name=s))
            print('TT375 actually executed',s,'touch',bool(out['actual_touch_for_audit']),'paid',out['own_paid'],'answered',out['powered_answer'],flush=True)


def sensor(stage):
    p=seal();info,f,doc,c,row=stereo.archive();base=_read(stereo.BASE);clock=p['start_public_search_clock']
    wanted=p['first_population'] if stage=='first' else _read(RESULT)['next_population']
    seen=[]
    for w in wanted:
        name=w['id'];physical=ROOT/'physical'/(name+'.json.gz');raw=_read(physical)
        target=ROOT/'physical'/(name+'-camera.json.gz')
        if target.exists():
            old=_read(target)
            if old['source_actual_sha256']!=_hash(physical):raise ValueError('Image evidence no longer matches actual arm')
            seen.append(old);continue
        actions=row['actions'][:clock]+raw['issued_suffix']
        if digest_json(actions)!=raw['physical_commands_sha256']:raise ValueError('Replay actual native phase without adding commands')
        d=stereo.capture(c,row['shot'],actions,raw['events'],raw['placements'],doc['ready'],
                         [r for r in row['searches'] if r['tick']<clock],clock,clock*DT+1.)
        x0=base['raw']['public_estimate'][:clock];x1=d['raw']['public_estimate'][:clock]
        if x0!=x1:raise ValueError('Original exact public selection prefix changed before motion')
        e=dict(d,source_actual_sha256=_hash(physical),protocol_sha256=_hash(PLAN),same_prehandoff_optics=True,name=name)
        _write(target,e);seen.append(e)
        print('TT375 measured actual optical effect',name,d['selected_observer'],flush=True)
    return seen


def quality(d,clock):
    echo=d['selected_observer'];raw=d['raw'];state=np.asarray(raw['encoder_blade']);history=[]
    for m in raw['stereo_exposures']:
        j=m['tick'];p=m['point']
        if p is None or not clock<=j<min(len(state),clock+27) or m['reprojection_px']>1.6 or not -.8>p[1]>-1.75:continue
        if echo and j*DT>echo['time_s']:continue
        distance=float(np.linalg.norm(np.asarray(p)-state[j,7:10]))
        history.append(distance)
    return dict(observed_deflection=echo is not None,outgoing_y=None if echo is None else echo['outbound'][1],
                minimum_public_center_gap_m=min(history,default=None),optical_clocks=len(history))


def learn(stage):
    p=seal();starting=quality(_read(stereo.BASE),p['start_public_search_clock'])
    names=list(p['first_population']);kids=[]
    if stage=='refined':kids=_read(RESULT)['next_population'];names+=kids
    rows=[]
    for w in names:
        name=w['id']; f=ROOT/'physical'/(name+'.json.gz');a=_read(f)
        camera=ROOT/'physical'/(name+'-camera.json.gz');s=_read(camera)
        if s['source_actual_sha256']!=_hash(f):raise ValueError('No actual measured after-action image')
        rows.append(dict(w=w,public=quality(s,p['start_public_search_clock']),own_pay=a['own_paid'],
                         answered=a['powered_answer'],receipt=_hash(f),optical=_hash(camera)))
    success=[q for q in rows if q['answered']]
    after=[];updated=None
    if success:updated=success[0]['w']
    elif stage=='first':
        gains=[x for x in rows if x['public']['outgoing_y'] is not None and
                           x['public']['outgoing_y']>=starting['outgoing_y']+READOUT_BOUND]
        if gains:
            chosen=max(gains,key=lambda x:x['public']['outgoing_y']);q=chosen['w']
            # Two bounded derivative-free continuations from actual altered
            # trajectories only. Do not generate them from a nominal rank.
            after=[dict(q,id='r1',pace_offset_clocks=float(np.clip(q['pace_offset_clocks']+.85,-1.5,3.)),
                                  drive_displacement_m=float(np.clip(q['drive_displacement_m']+.020,.025,.085))),
                   dict(q,id='r2',center_scale=float(np.clip(q['center_scale']+.20,.7,1.50)),
                                  drive_displacement_m=float(np.clip(q['drive_displacement_m']+.012,.025,.085)))]
    out=dict(protocol_sha256=_hash(PLAN),starting_camera_quality=starting,stage=stage,executed_exploration=rows,
             next_population=after if stage=='first' else kids,new_paid_readonly_shape=updated,
             finished=bool(updated or stage=='refined' or not after))
    _write(RESULT,out);print('TT375 acquisition result',out,flush=True)
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','first','first-camera','learn-first','refined','refined-camera','learn-refined'))
    s=cli.parse_args().stage
    if s=='seal':seal()
    elif s.startswith('learn-'):learn(s.removeprefix('learn-'))
    elif s.endswith('-camera'):sensor(s.removesuffix('-camera'))
    elif s=='first':native([None,*seal()['first_population']])
    else:native(_read(RESULT)['next_population'])
