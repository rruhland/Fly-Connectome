"""High-rate optical reuse of fixed, already issued original practice tapes.

Only public camera centers, standard tracker outputs, own encoders and issued
references enter the learner bank. Native scores/events live in a separate
acquisition receipt and do not label the contact learner.
"""
import argparse
from pathlib import Path
from time import monotonic,process_time

import numpy as np

from . import tt75_ordinary_play as tt
from .tt91_packed_retina import CulledMonoRetina
from .tt4_transfer_trial import _read,_write,_hash

ROOT=tt.ROOT/'contact-learning'
PLAN=ROOT/'practice.protocol.json'
BANK=ROOT/'practice120.npz'
OUT=ROOT/'practice120.json.gz'


def freeze():
    source=_read(tt.tt80.season.CARRY)
    evaluation={c['id'] for c in _read(tt.tt80.PLAN)['practice']}
    cards=source['cards'][:12]
    if len(cards)!=12 or {c['id'] for c in cards}&evaluation:raise ValueError('Practice/evaluation releases overlap')
    _write(PLAN,dict(schema='tt75_public_contact_practice_v1',source=str(tt.tt80.season.CARRY),
        source_sha256=_hash(tt.tt80.season.CARRY),cards=cards,
        host_sha256=_hash(Path(__file__)),renderer_sha256=_hash(Path(__file__).with_name('tt91_packed_retina.py')),
        maximum_cpu_seconds=360,maximum_wall_seconds=1200,maximum_control_ticks=sum(len(r['actions']) for r in source['rows'][:12]),
        scope='First12 existing original CARRY physical action tapes, all outcomes, no new draws or outcome-based selection. Exact issued commands are physically replayed; every prefix is charged. Standard30Hz RGB tracks the ball. Actual120Hz high-resolution crops are acquired when the previous public track is missing or reports z<1.20m; this acquisition-only resource gate does not change actions. All incoming/outgoing valid observations and missing samples are retained. The bank contains only public optical/proprioceptive signals, never native ball state, contact flags or reward labels. Native event parity/scores remain separate audit fields. Fit once using delayed optical targets, then freeze before evaluation.'))


def run():
    if OUT.exists() or BANK.exists():raise ValueError('Do not overwrite physical practice')
    plan=_read(PLAN)
    if (_hash(Path(plan['source']))!=plan['source_sha256'] or _hash(Path(__file__))!=plan['host_sha256']):
        raise ValueError('Changed sealed practice source')
    old=_read(Path(plan['source']));mpc=tt.tt80.course.mpc
    sensor=[];groups=[];legacy=[];encoders=[];references=[];exposed=[]
    doc=dict(schema='tt75_public_contact_practice_v1',protocol_sha256=_hash(PLAN),rows=[],complete=False,
        actual_control_ticks=0,public_bank=str(BANK));wall,cpu=monotonic(),process_time()

    def save(status=None):
        doc.update(wall_seconds=monotonic()-wall,cpu_seconds=process_time()-cpu)
        if status:doc.update(complete=True,status=status)
        temporary=BANK.with_name(BANK.name+'.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,sensor=np.asarray(sensor),groups=np.asarray(groups,dtype=np.int64),
                legacy=np.asarray(legacy),encoders=np.asarray(encoders),references=np.asarray(references),
                exposed=np.asarray(exposed,dtype=bool),period=1/120,position_sigma_z=.0003)
        temporary.replace(BANK);doc['public_bank_sha256']=_hash(BANK);_write(OUT,doc)

    with tt.tt80.enabled(),mpc.centered(old['ready']):
      for index,card in enumerate(plan['cards']):
        if process_time()-cpu>=plan['maximum_cpu_seconds'] or monotonic()-wall>=plan['maximum_wall_seconds']:
            save('bounded_partial');return
        arena=mpc.arena();wide,rig,*_=mpc.resources(arena);retina=CulledMonoRetina(arena,rig,wide)
        eye=mpc.Vision(rig,arena.control_dt,raw=True);eye.eye=mpc.LearnedOptics(eye.eye,tt.tt80.course.OPTIC)
        source=old['rows'][index];next_image=0.;active=True;original=arena._contacts;start=len(sensor)
        before=process_time();completed=False
        try:
            arena.launch(source['shot'],card=card);arena.partner.reset(seed=card['seed'])

            def capture(now):
                nonlocal next_image
                point=retina.capture(now)[0] if active else None
                sensor.append(np.r_[now,np.full(3,np.nan) if point is None else point])
                groups.append([card['id'],index,0]);encoders.append(arena.joints.copy())
                references.append(arena.data.ctrl[arena._arm_ids[1][2]].copy());exposed.append(active)
                latest=eye.eye.latest
                if latest is None:legacy.append(np.full(6,np.nan))
                else:
                    p,v=latest.advance(now);legacy.append(np.r_[p,v])
                next_image+=1/120

            def contacts(incoming):
                original(incoming)
                now=float(arena.data.time)
                if now>=next_image-1.e-8 and not (arena.terminated or arena.truncated):capture(now)

            arena._contacts=contacts;capture(0.)
            for tick,command in enumerate(source['actions']):
                if process_time()-cpu>=plan['maximum_cpu_seconds'] or monotonic()-wall>=plan['maximum_wall_seconds']:break
                q=arena.joints
                x=mpc.observed(eye,tick,wide.capture() if tick%2==0 else None,q)
                active=x is None or x[2]<1.20
                _,_,done,capped,_=arena.exchange(command,mpc.FAR_COMMAND)
                doc['actual_control_ticks']+=1
                if done or capped:completed=True;break
            exact=tt.held.school.digest_json(arena.events)==tt.held.school.digest_json(source['events'])
            if completed and not exact:raise ValueError('Practice source physics changed')
            doc['rows'].append(dict(index=index,card=card,completed=completed,
                exact_recorded_physics=exact,actual_control_ticks=int(arena.steps),
                optical_samples=len(sensor)-start,actual_exposures=retina.calls,valid_stereo=retina.valid,
                sensor_cpu_seconds=retina.cpu,case_cpu_seconds=process_time()-before,
                audit_score=mpc.audit(arena.events,opening_side=1),audit_events=arena.events))
            save();print(index+1,card['id'],'ticks',arena.steps,'samples',len(sensor)-start,
                'exposed',retina.calls,'valid',retina.valid,'exact',exact,flush=True)
            if not completed:save('bounded_partial');return
        except BaseException as error:
            doc.update(error=repr(error),incomplete_case=index,incomplete_case_ticks=int(arena.steps))
            save();raise
        finally:
            arena._contacts=original
            if retina.crop.renderer._gl_context is not None:retina.crop.renderer._gl_context.make_current()
            retina.close()
            if wide.renderer._gl_context is not None:wide.renderer._gl_context.make_current()
            wide.close();arena.close()
    save('completed_fixed12')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('plan','run'))
    a=parser.parse_args();freeze() if a.mode=='plan' else run()
