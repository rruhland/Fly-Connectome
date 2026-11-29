"""Development attainment gate before a separately fixed fresh warning course."""
import argparse
from hashlib import sha256
from pathlib import Path
import os
from time import monotonic,process_time
from unittest.mock import patch

import numpy as np

from . import tt172_body_trial as trial
from . import tt177_paid_servo as control
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card,opening_candidates

ROOT=Path('artifacts/tt177_paid_servo')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'development.json.gz'


def seal():
    if PLAN.exists():raise ValueError('Do not change frozen servo protocol')
    old=_read(trial.PLAN)
    if not _read(trial.OUT)['complete']:raise ValueError('Finish previous native worker first')
    files=(trial.PLAN,trial.OUT,trial.learned.FIT,trial.learned.WARNING/'readouts.npz',
        trial.learned.WARNING/'train.json.gz',trial.learned.WARNING/'exam.json.gz',
        Path(trial.__file__),Path(control.__file__),Path(__file__),trial.SOURCE)
    used=set(_read(trial.learned.ROOT/'fit.json')['train_release_ids'])|set(_read(trial.learned.ROOT/'fit.json')['held_release_ids'])
    for p in (trial.mpc.BANK.with_suffix('.json'),trial.course.PRACTICE.with_suffix('.json')):
        used.update(r['card']['id'] for r in _read(p)['practice'])
    feed=Path('/tmp/tt25-rallies.json');shots=trial.mpc.measured_launches(feed)
    pool=sorted(s['id'] for s in opening_candidates(shots) if s['id'] not in used)
    rng=np.random.default_rng(17796029)
    fresh=[dict(card(int(sid),'full',i,int(rng.integers(1,2**30))),profile='reach',opening='random',
        reply_seed=int(rng.integers(1,2**30))) for i,sid in enumerate(rng.choice(pool,16,replace=False))]
    plan=dict(schema='tt177_direct_paid_endpoint_v1',cases=old['cases'][:3],ready=old['ready'],
        sources={str(p):_hash(p) for p in files},feeds_sha256=_hash(feed),nice=3,
        parameters=dict(kp=control.KP,kd=control.KD,velocity_ema=control.VELOCITY_EMA,
            endpoint_seconds=.2,window_controls=12,handoff_y=-.25,warning_threshold=.5),
        development_rule='Six actual source-prefix pairs, same3 known development warnings asTT172, alternating order. Full closed-loop current q and smoothed observed qdot drive a direct reference-rate controller toward q0+.2*frozen_paid_velocity; standard motor slew and joint limits clamp commands/goal. Ordinary actor still advances, but its desired reference is replaced during the early servo; there is no additive failed-motion term. Earliest handoff at observed y<=-.25 or12controls. Stock action/native/cue parity required. Record actual raw RGB SHA per exposure: all frames through the first changed action must match. Before new game qualification require >.005rad smaller measured target distance at actual handoff on >=2/3 development warnings; all3 count. No gain, classifier, field, duration or handoff sweep.',
        fresh_cards=fresh,fresh_excluded_ids=sorted(used),fresh_seed=17796029,
        fresh_rule='Prechosen16 independent measured release IDs and seed streams, excluded from body/classifier train/exam and motor pretraining. Only after development attainment gate. Ordinary original random opponent with full reach draw law, normal ready,30Hz fixed stereo/60Hz own commands, ordinary live reward updates. Pair each treatment point with stock from the same actual pregame motor bank; only treatment carries. Max16alternations per game, include all wrong warnings and all nonalert protected controls. Stop after first8 if no genuine same-offer paid+answered rescue; otherwise complete16. Invalid/censored outcomes and prefix costs stay in receipt. No assessment case is used to refit or select a controller.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,plan)


def episode(plan,case,mode):
    resources=trial.mpc.resources;state={};frames=[]
    def create(arena):
        result=resources(arena);camera,rig,stride,lower,upper=result
        state.update(stride=stride,lower=lower,upper=upper)
        capture=camera.capture
        def record():
            images=capture();digest=sha256()
            for key in ('left','right'):digest.update(images[key].tobytes())
            frames.append(dict(tick=arena.steps,rgb_sha256=digest.hexdigest()))
            return images
        camera.capture=record
        return result
    def factory(*,enabled):
        return control.Servo(enabled=enabled,**state)
    with patch.object(trial.mpc,'resources',create),patch.object(trial.learned,'Correction',factory):
        answer=trial.episode(plan,case,mode)
    answer['raw_stereo_frames']=frames
    return answer


def compare(case,arms,source):
    basic=trial.contrast(case,arms,source)
    if not basic['acted']:raise ValueError('Expected frozen development warning abstained')
    cold,warm=[arms[k] for k in ('stock','correction')]
    gate=next(r for r in warm['gates'] if r['acted']);handoff=warm['handoff']['tick']
    target=np.asarray(gate['target'])
    distance={name:float(np.linalg.norm(np.asarray(arm['observations'][handoff]['q'][:5])-target))
        for name,arm in [('stock',cold),('correction',warm)]}
    rgb=[[f for f in arm['raw_stereo_frames'] if f['tick']<=gate['tick']] for arm in (cold,warm)]
    parity=rgb[0]==rgb[1]
    if not parity:raise ValueError('Independent actual RGB acquisition differs before warning actuation')
    return dict(**basic,actual_handoff=warm['handoff'],target=target.tolist(),
        fitted_velocity=gate['fitted_velocity'],target_clipped=gate['target_clipped'],
        target_distance_rad=distance,distance_reduction_rad=distance['stock']-distance['correction'],
        attained_improvement=distance['stock']-distance['correction']>.005,
        raw_stereo_prefix_exact=parity,matched_stereo_exposures=len(rgb[0]),
        rate_clip_controls=sum(any(r['rate_clipped']) for r in warm['correction_commands']),
        joint_clip_controls=sum(any(r['joint_clipped']) for r in warm['correction_commands']))


def develop():
    plan=_read(PLAN)
    if os.getpriority(os.PRIO_PROCESS,0)!=3:raise ValueError('Use one nice3 worker')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Changed fixed source')
    if OUT.exists():raise ValueError('No repeated/selected development outcomes')
    source=_read(trial.SOURCE);out=dict(protocol_sha256=_hash(PLAN),rows=[],complete=False,actual_controls=0)
    cpu=process_time();wall=monotonic()
    with trial.enabled(),trial.mpc.centered(plan['ready']):
        for i,case in enumerate(plan['cases']):
            record=dict(case=case,arms={});out['rows'].append(record)
            for mode in (('stock','correction') if i%2==0 else ('correction','stock')):
                record['arms'][mode]=episode(plan,case,mode)
                out['actual_controls']+=len(record['arms'][mode]['row']['actions'])
                out.update(cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-wall);_write(OUT,out)
                print(i,case['card']['id'],mode,record['arms'][mode]['row']['score']['learner'],flush=True)
            record['comparison']=compare(case,record['arms'],source);_write(OUT,out)
            print('attainment',case['card']['id'],record['comparison']['target_distance_rad'],
                'improved',record['comparison']['attained_improvement'],flush=True)
    count=sum(r['comparison']['attained_improvement'] for r in out['rows'])
    out.update(complete=True,target_improvements=count,fresh_eligible=count>=2,
        cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-wall)
    _write(OUT,out);print('development complete',count,'fresh eligible',count>=2,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('seal','develop'))
    args=parser.parse_args();seal() if args.mode=='seal' else develop()
