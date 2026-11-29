"""Prechosen independent ordinary games after the physical attainment gate."""
import argparse
from pathlib import Path
import os
from time import monotonic,process_time
from unittest.mock import patch

from . import tt177_servo_trial as development
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

trial=development.trial
ROOT=development.ROOT
PLAN=ROOT/'fresh.protocol.json'
OUT=ROOT/'fresh.json.gz'


def seal():
    dev=_read(development.OUT);old=_read(development.PLAN)
    if not dev['complete'] or not dev['fresh_eligible'] or dev['target_improvements']<2:
        raise ValueError('Actual physical development attainment gate did not pass')
    sources={**old['sources'],str(development.OUT):_hash(development.OUT),
        str(development.PLAN):_hash(development.PLAN),str(Path(__file__)):_hash(Path(__file__)),
        str(trial.season.CARRY):_hash(trial.season.CARRY),
        str(trial.season.CARRY.with_suffix('').with_suffix('.npz')):_hash(trial.season.CARRY.with_suffix('').with_suffix('.npz'))}
    plan=dict(schema='tt177_fresh_live_control_v1',cases=[dict(card=c,leg=7) for c in old['fresh_cards']],
        ready=old['ready'],sources=sources,feeds_sha256=old['feeds_sha256'],nice=3,
        rule=old['fresh_rule'],max_cpu_seconds=450,max_wall_seconds=1800,
        execution='Starting from original CARRY48, pair each prechosen ordinary point from the identical actual current treatment bank/serial. Both arms learn normal actual late motor reward credit; only treatment carries between games. The early paid-body field and warning remain frozen. Whole cap16alternations is a bounded point, not natural termination when cap reached. Stop after8 without any genuine first-alert same-offer paid+answered rescue; otherwise finish16. Check time before beginning a pair, never silently truncate or omit a started arm. Include protected no-action cases, false warnings and unsupported alerts. Preserve full point and motor banks.')
    if PLAN.exists() and _read(PLAN)!=plan:raise ValueError('Changed frozen fresh assessment')
    _write(PLAN,plan)


def first_alert_outcome(record):
    cold,warm=[record['arms'][k] for k in ('stock','correction')]
    gates=[g for g in warm['gates'] if g['acted']]
    if not gates:
        parity={key:digest_json(cold['row'][key])==digest_json(warm['row'][key])
            for key in ('actions','events','placements','score','searches','memory','motor_audit')}
        parity['rgb']=cold['raw_stereo_frames']==warm['raw_stereo_frames']
        parity['learned_bank']=cold['checkpoint_sha256']==warm['checkpoint_sha256']
        if not all(parity.values()):raise ValueError('Protected no-alert ordinary control changed')
        return dict(acted=False,protected_parity=parity,same_offer_rescue=False,paid_answered_rescue=False,
            same_offer_loss=False,wrong_warning=False)
    gate=gates[0];tick=gate['tick']
    prefix=cold['row']['actions'][:tick]==warm['row']['actions'][:tick]
    rgb=[ [f for f in arm['raw_stereo_frames'] if f['tick']<=tick] for arm in (cold,warm)]
    if not prefix or rgb[0]!=rgb[1]:raise ValueError('Fresh actual prefix differs before first warning')
    events=[e for e in warm['row']['events'] if e['kind']=='contact' and e['side']==-1 and e['step']<=tick]
    if not events:return dict(acted=True,gate=gate,supported=False,reason='No actual preceding far hit',
        same_offer_rescue=False,paid_answered_rescue=False,same_offer_loss=False,wrong_warning=False)
    far=events[-1]
    offers=[]
    for arm in (cold,warm):
        offers.append(next((v for v in arm['row']['placements']['delivered'] if digest_json(v['far_contact'])==digest_json(far)),None))
    if any(v is None for v in offers):
        return dict(acted=True,gate=gate,supported=False,reason='Actual target table-bounce receipt absent',
            same_offer_rescue=False,paid_answered_rescue=False,same_offer_loss=False,
            wrong_warning=bool(offers[0] and offers[0]['near_landed']),
            cold_paid=None if offers[0] is None else bool(offers[0]['near_landed']),
            correction_paid=None if offers[1] is None else bool(offers[1]['near_landed']),
            unsupported_action_loss=bool(offers[0] and offers[0]['near_landed'] and
                (offers[1] is None or not offers[1]['near_landed'])),
            matched_far_contact=far)
    same={key:digest_json(offers[0][key])==digest_json(offers[1][key]) for key in ('far_contact','near_bounce','receive_line')}
    cold_paid,warm_paid=[bool(v['near_landed']) for v in offers]
    answered=any(v['leg']==offers[1]['leg']+1 and v['near_bounce'] is not None
        for v in warm['row']['placements']['delivered'])
    rescue=all(same.values()) and warm_paid and not cold_paid
    handoff=warm['handoff'];separation=None
    if handoff and handoff['tick']<min(len(cold['observations']),len(warm['observations'])):
        import numpy as np
        q=np.array([arm['observations'][handoff['tick']]['q'][:5] for arm in (cold,warm)])
        separation=float(np.max(abs(q[1]-q[0])))
    return dict(acted=True,gate=gate,supported=all(same.values()),actual_leg=offers[1]['leg'],
        exact_prefix=prefix,exact_raw_stereo_prefix=True,matched_incoming=same,
        cold_paid=cold_paid,correction_paid=warm_paid,correction_answered=answered,
        same_offer_rescue=rescue,paid_answered_rescue=rescue and answered,
        same_offer_loss=all(same.values()) and cold_paid and not warm_paid,
        wrong_warning=cold_paid,handoff=handoff,actual_handoff_q_separation_rad=separation)


def run():
    plan=_read(PLAN)
    if os.getpriority(os.PRIO_PROCESS,0)!=3:raise ValueError('Use one nice3 worker')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Frozen fresh source changed')
    if OUT.exists():raise ValueError('No repeated/selective fresh assessment')
    feeds=Path('/tmp/tt25-rallies.json')
    if _hash(feeds)!=plan['feeds_sha256']:raise ValueError('Changed measured launch source')
    shots=trial.mpc.measured_launches(feeds)
    current_path=trial.season.CARRY.with_suffix('').with_suffix('.npz')
    _,serial=trial.load_bank(current_path);initial=_read(trial.season.CARRY)
    digest=initial['rows'][-1]['memory']['after']
    out=dict(protocol_sha256=_hash(PLAN),rows=[],complete=False,actual_controls=0,
        initial_checkpoint=str(current_path),initial_sha256=_hash(current_path))
    begun=process_time();wall=monotonic()
    with trial.enabled(),trial.mpc.centered(plan['ready']):
        for i,spec in enumerate(plan['cases']):
            if process_time()-begun>plan['max_cpu_seconds'] or monotonic()-wall>plan['max_wall_seconds']:
                out['stopped']='Predeclared resource bound before starting another pair';break
            case=dict(spec,index=i,shot=shots[spec['card']['id']],pregame=str(current_path),
                pregame_sha256=_hash(current_path),serial=serial,memory=digest)
            record=dict(case=case,arms={});out['rows'].append(record)
            for mode in (('stock','correction') if i%2==0 else ('correction','stock')):
                created={};original=trial.season.Player
                def actor(*args,**kwargs):
                    model=original(*args,**kwargs);created['model']=model;return model
                with patch.object(trial.season,'Player',actor):
                    result=development.episode(plan,case,mode)
                checkpoint=ROOT/f'fresh-{i:02}-{mode}.npz'
                result['checkpoint_sha256']=trial.course.save(created['model'],checkpoint)
                result['checkpoint_path']=str(checkpoint)
                record['arms'][mode]=result;out['actual_controls']+=len(result['row']['actions'])
                out.update(cpu_seconds=process_time()-begun,wall_seconds=monotonic()-wall);_write(OUT,out)
                print(i,case['card']['id'],mode,result['row']['score']['learner'],len(result['row']['actions']),flush=True)
            record['comparison']=first_alert_outcome(record)
            warm=record['arms']['correction'];current_path=Path(warm['checkpoint_path']);serial+=1
            digest=warm['row']['memory']['after'];_write(OUT,out)
            print('first-alert',i,record['comparison'],flush=True)
            if i==7 and not any(r['comparison']['paid_answered_rescue'] for r in out['rows']):
                out['stopped']='No same-offer paid-and-answered rescue in prechosen first8 games';break
    out.update(complete=True,cpu_seconds=process_time()-begun,wall_seconds=monotonic()-wall,
        started_pairs=len(out['rows']),planned_pairs=len(plan['cases']))
    out['paid_answered_rescues']=sum(r['comparison']['paid_answered_rescue'] for r in out['rows'])
    _write(OUT,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('seal','run'))
    args=parser.parse_args();seal() if args.mode=='seal' else run()
