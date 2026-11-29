"""One actual reward update, unchanged actor, three new lower central arrivals."""
import argparse
from ast import literal_eval
from collections import deque
from pathlib import Path
from time import monotonic,process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .tt150_paid_center import ROOT,read,write

PLAN=ROOT/'transfer.protocol.json'
SCOUT=ROOT/'scout.json'
RESULT=ROOT/'transfer.json'
BEFORE=Path('artifacts/tt111_fresh_continuation/live-168.npz')
AFTER=Path('artifacts/tt111_fresh_continuation/live-180.npz')
SOURCE=Path('artifacts/tt111_fresh_continuation/live-192.json.gz')
PUBLIC=ROOT/'public-donors-fixed.npz'


def banks_and_plan():
    from . import tt38_joint_mpc as mpc
    from . import tt42_learning_course as course
    from .tt39_joint_credit import Credited
    from .tt37_opponent import draw
    from .tt4_transfer_trial import _hash
    source=read(SOURCE)[0];donor=source['rows'][168]
    with np.load(BEFORE) as archive:
        bank=list(zip(archive['states'],archive['goals'],map(literal_eval,archive['tags']),strict=True))
        serial=int(archive['serial'])
    def memory(rows):
        obj=Credited.__new__(Credited);obj.online=deque(rows,maxlen=768);return obj
    cold=memory(bank)
    if cold.digest()!=donor['memory']['before']:raise ValueError('Wrong actual predonor bank')
    tag=('live',serial+1,1)
    with np.load(AFTER) as archive:
        actual=[(s,g,t) for s,g,t in zip(archive['states'],archive['goals'],map(literal_eval,archive['tags']),strict=True) if t==tag]
    landing=next(s['landing'] for s in donor['score']['shots'] if s['side']==1)
    reward=next(e for e in donor['events'] if e['kind']=='legal_return' and e['side']==1 and e['time']==landing)
    with np.load(PUBLIC) as archive:
        which=np.flatnonzero(archive['group'][:,0]==3)
        camera=archive['camera'][which];q=archive['encoders'][which];refs=archive['references'][which]
    replay=[]
    for i in range(reward['step']):
        x=None if not np.isfinite(camera[i,1:]).all() else camera[i,1:]
        replay.append((i,x,q[i],refs[i],refs[i+1]))
    rebuilt=memory(bank);count=rebuilt.keep(replay,tag)
    inserted=list(rebuilt.online)[-count:]
    if count!=4 or len(actual)!=count:raise ValueError('Different single-reward credit')
    errors=[max(np.max(abs(s-a)),np.max(abs(g-b))) for (s,g,t),(a,b,u) in zip(inserted,actual,strict=True)]
    if max(errors)>1.e-12:raise ValueError('Actual public replay does not reproduce saved lesson')
    warm=memory([*bank,*actual])
    bankmeta={}
    for name,mem in [('cold',cold),('warm',warm)]:
        model=SimpleNamespace(priors=mem,serial=serial+1)
        path=ROOT/(name+'.npz');checksum=course.save(model,path)
        bankmeta[name]=dict(path=str(path),sha256=checksum,serial=serial+1,digest=mem.digest())
    held=read(Path('artifacts/tt123_continual_transfer/protocol.json'))[0]['assessment']
    training=read(Path('artifacts/tt111_fresh_continuation/course.json'))[0]
    if {c['id'] for c in held}&({c['id'] for c in training['practice']}|set(training['exclude'])):
        raise ValueError('Prospective launches overlap training')
    rng=np.random.default_rng(1500319);order=rng.permutation(len(held));candidates=[];attempts=0
    while len(candidates)<24 and attempts<20000:
        item=dict(held[int(order[attempts%len(order)])],seed=int(rng.integers(1,2**30)),
            reply_seed=int(rng.integers(1,2**30)))
        attempts+=1;target,_=draw(item,0,'random',None)
        if abs(target[0])<=.08 and 1.010<=target[2]<1.030:
            candidates.append(item)
    if len(candidates)!=24:raise ValueError('Insufficient candidate original-law draws')
    protocol=dict(schema='tt150_one_reward_transfer_v1',banks=bankmeta,donor=dict(source=str(SOURCE),
        index=168,release=8737,tag=tag,credited=count,reconstruction_max_abs_error=max(errors)),
        sources={str(p):_hash(p) for p in (SOURCE,BEFORE,AFTER,PUBLIC,Path(__file__))},
        candidates=candidates,ready=source['ready'],random_seed=1500319,
        selection='24 fixed new seed streams on training-disjoint measured held launches. Requested-goal prefilter only reduces scouting cost: |desiredx|<=.08,z in[1.010,1.030). Original broad uniform draw law is unchanged. Physically scout with ordinary neutral ready arm; select first3 distinct releases with actual incoming y=-1.53 crossing |x|<.08,z in[.990,1.000), positive valid incoming table bounce, before own paddle contact. Pairwise scaled(x,z,vx,vy,vz) distance>.5. No selection by return or policy score. All scouts count; fewer than3 is an explicitly incomplete falsifier.',
        trial='Fixed cold/warm first-opportunity prefixes (ordinary cap2), alternating order. Both restore same serial boundary and768capacity. Only the4 actual snippets from one real reward differ. Ordinary30Hz visual tracker, motor policy and search budget28 unchanged, memory frozen in tests. No labels/IDs/seed/time or scout telemetry are policy inputs. Actual first return and face/radius decide gained authority; no radius, duration, guard or extra-lesson sweep if absent.')
    # Normalize the literal provenance tuple to on-disk JSON form.
    import json
    protocol=json.loads(json.dumps(protocol))
    if PLAN.exists() and read(PLAN)[0]!=protocol:raise ValueError('Changed frozen transfer')
    write(PLAN,protocol);print('lesson',count,'error',max(errors),'candidate streams',len(candidates))


def scout(feeds):
    from . import tt38_joint_mpc as mpc
    from .tt54_training_speedups import enabled
    from .tt4_transfer_trial import _hash
    plan=read(PLAN)[0]
    if SCOUT.exists():raise ValueError('Do not change/rescout the selection')
    shots=mpc.measured_launches(feeds)
    data=dict(protocol_sha256=_hash(PLAN),rows=[],selected=[],complete=False,actual_control_ticks=0)
    begun,cpu=monotonic(),process_time();selected_ids=set()
    with enabled(),mpc.centered(plan['ready']):
      for index,card in enumerate(plan['candidates']):
        arena=mpc.arena();start_ticks=0;crossing=[]
        try:
            arena.launch(shots[card['id']],card=card);arena.partner.reset(seed=card['seed'])
            previous=[float(arena.data.time),arena.ball.copy(),arena.velocity.copy()];original=arena._contacts
            def contacts(incoming):
                original(incoming)
                now=float(arena.data.time);p=arena.ball.copy();v=arena.velocity.copy();t,old,oldv=previous
                if old[1]>-1.53>=p[1] and v[1]<0 and arena._last_hitter==-1:
                    a=(-1.53-old[1])/(p[1]-old[1])
                    crossing.append(dict(time=float(t+a*(now-t)),ball=(old+a*(p-old)).tolist(),
                        velocity=(oldv+a*(v-oldv)).tolist()))
                previous[:]=[now,p,v]
            arena._contacts=contacts
            for tick in range(200):
                _,_,done,capped,_=arena.exchange(np.zeros(6),mpc.FAR_COMMAND)
                data['actual_control_ticks']+=1
                if done or capped or crossing:break
            offers=arena.point_placements()['delivered']
            valid=bool(offers and offers[0]['near_bounce'] and crossing)
            chosen=False;why='not a measured valid incoming crossing'
            if valid:
                at=crossing[0];x,_,z=at['ball'];v=at['velocity'];key=np.r_[x,z,v]/[.04,.01,.5,.5,.5]
                diverse=all(np.linalg.norm(key-np.r_[s['crossing']['ball'][0],s['crossing']['ball'][2],s['crossing']['velocity']]/[.04,.01,.5,.5,.5])>.5 for s in data['selected'])
                chosen=bool(abs(x)<.08 and .990<=z<1.000 and card['id'] not in selected_ids and diverse)
                why='selected' if chosen else 'outside fixed geometry/diversity criterion'
            record=dict(index=index,card=card,shot=shots[card['id']],crossing=crossing[0] if crossing else None,
                selected=chosen,reason=why,actual_control_ticks=arena.steps,events=arena.events,
                first_offer=offers[0] if offers else None)
            data['rows'].append(record)
            if chosen:data['selected'].append(record);selected_ids.add(card['id'])
            data.update(cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-begun)
            write(SCOUT,data);print(index,card['id'],record['crossing'],why,flush=True)
            if len(data['selected'])==3:break
        finally:arena.close()
    data.update(complete=True,selected_count=len(data['selected']),cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-begun)
    write(SCOUT,data)


def test():
    import mujoco
    from . import tt38_joint_mpc as mpc
    from . import tt42_learning_course as course
    from . import tt46_continuous_season as season
    from .tt31_contacts import BladeContacts
    from .tt19_view_full_game import digest_json
    from .tt54_training_speedups import enabled
    from .tt4_transfer_trial import _hash
    plan=read(PLAN)[0];scouted=read(SCOUT)[0]
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Changed fixed transfer source')
    if not scouted['complete'] or len(scouted['selected'])!=3:raise ValueError('Three selected genuine arrivals required')
    if RESULT.exists():raise ValueError('Do not repeat or select transfer outcomes')
    data=dict(schema=plan['schema'],protocol_sha256=_hash(PLAN),scout_sha256=_hash(SCOUT),
        rows=[],complete=False,actual_control_ticks=0)
    begun,cpu=monotonic(),process_time();rank=season.fresh.shot.Coverage(read(season.fresh.RISK)[0])
    held={c['id'] for c in plan['candidates']}
    with np.load(AFTER) as archive:
        learned=[g for g,t in zip(archive['goals'],map(literal_eval,archive['tags']),strict=True) if t==tuple(plan['donor']['tag'])]
    with enabled(),mpc.centered(plan['ready']):
      for case_index,case in enumerate(scouted['selected']):
        case_result=dict(case=case,arms={});data['rows'].append(case_result)
        for mode in (('cold','warm') if case_index%2==0 else ('warm','cold')):
            arena=mpc.arena();wide,rig,stride,lo,hi=mpc.resources(arena)
            with np.load(mpc.BANK) as archive:raw=mpc.DeepField(archive,'local')
            with patch.object(mpc,'Fragments',lambda b,e:course.Carried(b,e,practice=[course.PRACTICE],held=held)):
                actor=season.Player(mpc.BANK,raw,coverage=rank,variant='elastic',budget=28)
            before=process_time();calls=[];contact_rows=[]
            try:
                meta=plan['banks'][mode]
                stub=dict(rows=[None]*(meta['serial']-1)+[dict(memory=dict(after=meta['digest']))],checkpoint_sha256=meta['sha256'])
                course.resume(actor,Path(meta['path']),stub)
                nominate=actor.priors.priors
                def counted(*args,**kwargs):
                    result=nominate(*args,**kwargs)
                    calls.append(any(online and any(np.array_equal(g,h) for h in learned) for g,online in result))
                    return result
                observer=BladeContacts(arena);contacts=arena._contacts
                blade,ball=arena._racket_ids[1],arena._geom_ids['ball']
                def measure(incoming):
                    contacts(incoming)
                    normal=arena.data.geom_xmat[blade].reshape(3,3)[:,2];center=arena.data.geom_xpos[blade]
                    for j,c in enumerate(arena.data.contact):
                        if c.efc_address<0 or set(c.geom)!={blade,ball}:continue
                        force=np.zeros(6);mujoco.mj_contactForce(arena.model,arena.data,j,force)
                        outward=c.frame[:3]*(1 if c.geom[0]==blade else -1);delta=c.pos-center
                        radius=float(np.linalg.norm(delta-normal*(delta@normal)))
                        contact_rows.append(dict(time=float(arena.data.time),alignment=float(outward@normal),
                            radial_m=radius,normal_force=float(force[0]),face_radius_m=float(arena.model.geom_size[blade,0])))
                with patch.object(actor.priors,'priors',counted),patch.object(arena,'_racket_contact',observer.observe),patch.object(arena,'_contacts',measure):
                    row=mpc.play(arena,wide,rig,stride,lo,hi,plan['ready'],case['card'],case['shot'],
                        raw,actor,course.OPTIC,'frozen',2,0)
                data['actual_control_ticks']+=len(row['actions'])
                deliveries=row['placements']['delivered'];first=deliveries[0] if deliveries else None
                match=bool(first and first['near_bounce']==case['first_offer']['near_bounce']
                    and first['far_contact']==case['first_offer']['far_contact'])
                case_result['arms'][mode]=dict(row=row,actual_same_scout_arrival=match,
                    new_lesson_nominated=sum(calls),nomination_calls=len(calls),
                    face_contacts=observer.scored(arena.events,opening_side=1),contact_microsteps=contact_rows,
                    cpu_seconds=process_time()-before)
                data.update(cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-begun)
                write(RESULT,data);print(case_index,mode,row['score']['learner'],'matched',match,'lesson',sum(calls),flush=True)
            finally:
                actor.close()
                if wide.renderer._gl_context is not None:wide.renderer._gl_context.make_current()
                wide.close();arena.close()
        cold,warm=[case_result['arms'][m]['row'] for m in ('cold','warm')]
        different=next((i for i,(a,b) in enumerate(zip(cold['actions'],warm['actions'])) if a!=b),None)
        case_result['contrast']=dict(cold=cold['score']['learner'],warm=warm['score']['learner'],
            first_different_command=different,all_commands_equal=cold['actions']==warm['actions'],
            exact_same_incoming=all(a['actual_same_scout_arrival'] for a in case_result['arms'].values()),
            event_prefix_equal=None if different is None else digest_json([e for e in cold['events'] if e['time']<=different/60])==digest_json([e for e in warm['events'] if e['time']<=different/60]))
        write(RESULT,data)
    data.update(complete=True,cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-begun)
    data['gained_same_incoming_returns']=sum(c['contrast']['warm']>c['contrast']['cold'] and c['contrast']['exact_same_incoming'] for c in data['rows'])
    write(RESULT,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('plan','scout','test'))
    parser.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'));args=parser.parse_args()
    if args.mode=='plan':banks_and_plan()
    elif args.mode=='scout':scout(args.feeds)
    else:test()
