"""Measure actual fixed-plane trajectories and paddle faces on paid tapes.

Only archived commands control these replays. Native ball/face measurements are
evaluator-only; separately retained camera/encoder/reference histories are the
only data eligible for a later learned controller.
"""
import argparse
import hashlib
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch

import numpy as np

from .tt150_paid_center import ROOT, read, write, fingerprint

PLAN=ROOT/'native-audit-fixed.protocol.json'
OUT=ROOT/'native-audit-fixed.json'
PUBLIC=ROOT/'public-donors-fixed.npz'
INVENTORY=ROOT/'inventory-expanded.json'


def freeze():
    inventory=read(INVENTORY)[0]
    candidates=inventory['low_near_center_payments']
    old=[r for r in candidates if r['old_class']=='center_low']
    near=sorted([r for r in candidates if abs(r['projected_deep_x'])<.10],
        key=lambda r:r['projected_deep_z'])
    selected=[];seen=set()
    for role,pool,limit in [('reported_low_center',old,3),('lowest_consistent_center',near,3)]:
        count=0
        for item in pool:
            if item['incoming_sha256'] in seen:continue
            selected.append(dict(item,role=role));seen.add(item['incoming_sha256']);count+=1
            if count==limit:break
    protocol=dict(schema='tt150_true_plane_face_audit_v1',cases=selected,
        inventory_sha256=read(INVENTORY)[1],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rule='Physically replay all3 old reported low-center payments plus the3 lowest distinct consistent-center payments in the frozen976-game normal corpus. Stop each prefix just after its already archived target return lands. Exact native event prefix required. Measure both x,z at the same actual incoming y=-1.53 plane using physics-substep interpolation, and first/force-weighted paddle face and margin. Capture ordinary30Hz public RGB tracking and60Hz own encoders/references separately. No learner or evaluator coordinate controls an action. No new draw or policy parameter. These are paid-prefix audits, not new full-game qualification.')
    if PLAN.exists() and read(PLAN)[0]!=protocol:raise ValueError('Changed fixed audit cases')
    write(PLAN,protocol)


def run():
    import mujoco
    from . import tt38_joint_mpc as mpc
    from . import tt42_learning_course as course
    from .tt31_contacts import BladeContacts
    from .tt54_training_speedups import enabled
    from .tt19_view_full_game import digest_json
    from .tt29_endurance import audit
    plan=read(PLAN)[0]
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=plan['script_sha256']:
        raise ValueError('Changed native audit code')
    if OUT.exists():raise ValueError('Do not select/repeat audit outcomes')
    data=dict(schema=plan['schema'],protocol_sha256=read(PLAN)[1],rows=[],complete=False,actual_control_ticks=0)
    camera=[];group=[];encoders=[];reference=[];commands=[]
    begun,cpu=monotonic(),process_time()
    sources={}
    def save():
        data.update(cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-begun)
        temporary=PUBLIC.with_name(PUBLIC.name+'.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,camera=np.asarray(camera),group=np.asarray(group),
                encoders=np.asarray(encoders),references=np.asarray(reference),commands=np.asarray(commands),period=1/60)
        temporary.replace(PUBLIC)
        data['public_bank_sha256']=hashlib.sha256(PUBLIC.read_bytes()).hexdigest()
        write(OUT,data)
    with enabled():
      for case_index,case in enumerate(plan['cases']):
        if case['source'] not in sources:
            document,checksum=read(Path(case['source']))
            if checksum!=case['source_sha256']:raise ValueError('Changed source payment')
            sources[case['source']]=document
        document=sources[case['source']];card=document['cards'][case['index']];row=document['rows'][case['index']]
        delivery=next(d for d in row['placements']['delivered'] if d['leg']==case['leg'])
        hit=delivery['near_contact']['time']
        shot=next(s for s in row['score']['shots'] if s['side']==1 and s['hit']==hit)
        stop=shot['landing']+1/60
        before=process_time();start_samples=len(camera);crossings=[];microcontacts=[];public_matches=[]
        with mpc.centered(document['ready']):
            arena=mpc.arena();wide,rig,stride,lower,upper=mpc.resources(arena)
            eye=mpc.Vision(rig,arena.control_dt,raw=True);eye.eye=mpc.LearnedOptics(eye.eye,course.OPTIC)
            observer=BladeContacts(arena)
            arena.launch(row['shot'],card=card);arena.partner.reset(seed=card['seed'])
            previous=[float(arena.data.time),arena.ball.copy()]
            original=arena._contacts
            blade,ball=arena._racket_ids[1],arena._geom_ids['ball']
            axes=arena._arm_ids[1][2]
            logical=np.asarray(document['ready']).copy()
            searches={s['tick']:s for s in row['searches']}
            def contacts(incoming):
                original(incoming)
                now=float(arena.data.time);position=arena.ball.copy()
                t,p=previous
                if p[1]>-1.53>=position[1] and arena.velocity[1]<0:
                    fraction=(-1.53-p[1])/(position[1]-p[1])
                    at=p+fraction*(position-p);when=t+fraction*(now-t)
                    crossings.append(dict(time=float(when),ball=at.tolist(),
                        interpolation_dt=now-t,source_target_precontact=bool(when<hit)))
                previous[:]=[now,position]
                normal=arena.data.geom_xmat[blade].reshape(3,3)[:,2]
                center=arena.data.geom_xpos[blade]
                for index,c in enumerate(arena.data.contact):
                    if c.efc_address<0 or set(c.geom)!={ball,blade}:continue
                    force=np.zeros(6);mujoco.mj_contactForce(arena.model,arena.data,index,force)
                    outward=c.frame[:3]*(1 if c.geom[0]==blade else -1)
                    delta=c.pos-center;radial=np.linalg.norm(delta-normal*(delta@normal))
                    radius=float(arena.model.geom_size[blade,0])
                    microcontacts.append(dict(time=now,normal_force=float(force[0]),
                        face_alignment=float(outward@normal),face_normal=normal.tolist(),
                        paddle_center=center.tolist(),contact_point=c.pos.tolist(),radial_m=float(radial),
                        geom_type=int(arena.model.geom_type[blade]),geom_size=arena.model.geom_size[blade].tolist(),
                        cylinder_face_margin_m=float(radius-radial) if arena.model.geom_type[blade]==mujoco.mjtGeom.mjGEOM_CYLINDER else None))
            arena._contacts=contacts
            target_paid=False
            try:
                with patch.object(arena,'_racket_contact',observer.observe):
                    for tick,command in enumerate(row['actions']):
                        q=arena.joints.copy()
                        x=mpc.observed(eye,tick,wide.capture() if tick%2==0 else None,q)
                        camera.append(np.r_[tick/60,np.full(6,np.nan) if x is None else x])
                        group.append([case_index,tick]);encoders.append(q);reference.append(logical.copy());commands.append(command)
                        if tick in searches:
                            note=searches[tick]
                            public_matches.append(bool(x is not None and np.allclose(x[:3],note['p'],rtol=0,atol=1.e-12)))
                        _,_,done,capped,_=arena.exchange(command,mpc.FAR_COMMAND)
                        data['actual_control_ticks']+=1
                        logical=np.clip(logical+stride*np.asarray(command),lower,upper)
                        target_paid=any(d['leg']==case['leg'] and d['near_landed'] for d in arena.point_placements()['delivered'])
                        if done or capped or float(arena.data.time)>=stop:break
                expected=[e for e in row['events'] if e['time']<=float(arena.data.time)+1.e-8]
                exact=digest_json(expected)==digest_json(arena.events)
                if not exact or not target_paid:raise ValueError('Paid source prefix did not replay exactly')
                faces=observer.scored(arena.events,opening_side=1)
                target_face=next(f for f in faces if f['time']==hit)
                next_hit=min([f['time'] for f in faces if f['time']>hit]+[float(arena.data.time)])
                force=[r for r in microcontacts if hit-1.e-8<=r['time']<min(next_hit,hit+.08)]
                weights=np.array([max(0.,r['normal_force']) for r in force])
                weighted=None if not weights.sum() else dict(
                    alignment=float(weights@np.array([r['face_alignment'] for r in force])/weights.sum()),
                    radial_m=float(weights@np.array([r['radial_m'] for r in force])/weights.sum()),
                    peak_normal_force=float(weights.max()),contact_samples=len(force))
                far_time=delivery['far_contact']['time']
                arrival=[r for r in crossings if far_time<r['time']<hit]
                result=dict(case=case,actual_control_ticks=arena.steps,exact_native_prefix=True,
                    target_return_paid=True,source_stop_time=float(arena.data.time),
                    actual_target_incoming_plane=arrival[0] if arrival else None,
                    first_contact_face=target_face,force_weighted_face=weighted,
                    contact_microsteps=force,public_samples=len(camera)-start_samples,
                    original_search_pv_matches=all(public_matches),matched_search_samples=len(public_matches),
                    native_prefix_own=audit(arena.events,opening_side=1)['learner'],
                    cpu_seconds=process_time()-before)
                data['rows'].append(result);save()
                print(case_index,case['release'],case['leg'],'plane',result['actual_target_incoming_plane'],
                    'face',target_face['face'],weighted,'ticks',arena.steps,flush=True)
            except BaseException as error:
                data.update(error=repr(error),incomplete_case=case_index,incomplete_case_steps=arena.steps,
                    incomplete_case_sim_time=float(arena.data.time));save();raise
            finally:
                arena._contacts=original
                if wide.renderer._gl_context is not None:wide.renderer._gl_context.make_current()
                wide.close();arena.close()
    data['complete']=True;save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('plan','run'))
    args=parser.parse_args();freeze() if args.mode=='plan' else run()
