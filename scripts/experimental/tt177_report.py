"""Independent receipt audit for physical servo feasibility and fresh utility."""
import argparse
from pathlib import Path

import numpy as np

from . import tt177_servo_trial as dev
from . import tt177_fresh_trial as fresh
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json


def stage_development():
    plan=_read(dev.PLAN);data=_read(dev.OUT)
    if not data['complete'] or len(data['rows'])!=3:raise ValueError('Incomplete fixed development')
    if data['protocol_sha256']!=_hash(dev.PLAN):raise ValueError('Changed development protocol')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Changed development source')
    cases=[]
    for row in data['rows']:
        cold,warm=[row['arms'][k] for k in ('stock','correction')]
        cue=next(g for g in warm['gates'] if g['acted']);h=warm['handoff']['tick']
        target=np.asarray(cue['target']);vp=(target-cue['q'])/.2
        distance={};velocity={}
        for name,arm in [('stock',cold),('correction',warm)]:
            q=np.asarray(arm['observations'][h]['q'][:5])
            prev=np.asarray(arm['observations'][h-1]['q'][:5])
            distance[name]=float(np.linalg.norm(q-target))
            velocity[name]=float(np.linalg.norm((q-prev)*60.-vp))
        check=row['comparison']
        if not(check['exact_prefix'] and check['same_incoming'] and check['raw_stereo_prefix_exact']):
            raise ValueError('Development source/camera/native incoming parity failed')
        cases.append(dict(release=row['case']['card']['id'],target_distance_rad=distance,
            handoff_velocity_error_rad_s=velocity,
            position_improved=distance['stock']-distance['correction']>.005,
            velocity_improved=velocity['correction']<velocity['stock'],
            actual_handoff=warm['handoff'],target_clipped=cue['target_clipped'],
            raw_stereo_prefix_exposures=check['matched_stereo_exposures'],
            cold_paid=check['cold'],correction_paid=check['warm'],
            rate_clip_controls=check['rate_clip_controls'],joint_clip_controls=check['joint_clip_controls']))
    return dict(actual_controls=data['actual_controls'],cpu_seconds=data['cpu_seconds'],wall_seconds=data['wall_seconds'],
        cases=cases,position_improvements=sum(r['position_improved'] for r in cases),
        velocity_improvements=sum(r['velocity_improved'] for r in cases),
        actual_return_rescues=sum(r['correction_paid']>r['cold_paid'] for r in cases),
        qualification='Known development warnings. Reduced physical joint-target distance and fitted-velocity error do not establish improved returns. The fitted velocity is an observed gate-to-gate average, not an instantaneous native label.')


def stage_fresh():
    plan=_read(fresh.PLAN);data=_read(fresh.OUT)
    if not data['complete']:raise ValueError('Fresh assessment still running or incomplete; do not qualify')
    if data['protocol_sha256']!=_hash(fresh.PLAN):raise ValueError('Changed fresh protocol')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Changed frozen fresh source')
    cases=[];current_digest=None;previous_serial=None
    totals={name:dict(own_returns=0,actual_controls=0,reward_updates=0,credited_fragments=0,
        natural_points=0,capped_points=0) for name in ('stock','correction')}
    for i,row in enumerate(data['rows']):
        expected=plan['cases'][i]['card']
        if row['case']['card']!=expected:raise ValueError('Fresh roster changed')
        if previous_serial is not None and row['case']['serial']!=previous_serial+1:
            raise ValueError('Treatment serial did not carry exactly once')
        if current_digest is not None and row['case']['memory']!=current_digest:
            raise ValueError('Actual treatment motor memory did not carry')
        previous_serial=row['case']['serial']
        for name,arm in row['arms'].items():
            if arm['row']['memory']['before']!=row['case']['memory']:
                raise ValueError('Paired arm started from a different actual motor bank')
            if _hash(Path(arm['checkpoint_path']))!=arm['checkpoint_sha256']:
                raise ValueError('Changed learned motor checkpoint')
            score=arm['row']['score']['learner'];diag=arm['row']['planner']
            totals[name]['own_returns']+=score;totals[name]['actual_controls']+=len(arm['row']['actions'])
            totals[name]['reward_updates']+=diag.get('updates',0)
            totals[name]['credited_fragments']+=diag.get('credited_fragments',0)
            totals[name]['natural_points']+=arm['row']['events'][-1]['kind']=='point'
            totals[name]['capped_points']+=arm['row']['events'][-1]['kind']!='point'
        current_digest=row['arms']['correction']['row']['memory']['after']
        result=fresh.first_alert_outcome(row)
        # Recompute from full native/public tapes, rather than trusting summaries.
        if result!=row['comparison']:raise ValueError('Fresh comparison does not reproduce')
        item=dict(index=i,release=expected['id'],serial=row['case']['serial'],
            whole_own_returns={name:arm['row']['score']['learner'] for name,arm in row['arms'].items()},
            first_alert=result)
        if result['acted']:
            warm=row['arms']['correction'];cold=row['arms']['stock'];g=result['gate'];h=warm['handoff']['tick']
            target=np.asarray(g['target'])
            if h<min(len(cold['observations']),len(warm['observations'])):
                item['actual_handoff_target_distance_rad']={name:float(np.linalg.norm(np.asarray(arm['observations'][h]['q'][:5])-target))
                    for name,arm in [('stock',cold),('correction',warm)]}
            if result.get('supported'):
                leg=result['actual_leg'];offer=next(v for v in warm['row']['placements']['delivered'] if v['leg']==leg)
                contact=offer.get('near_contact')
                item['actual_gate_to_contact_s']=None if contact is None else contact['time']-g['tick']/60.
                item['actual_handoff_to_contact_s']=None if contact is None else contact['time']-h/60.
                item['answer_censored_by_cap']=bool(result.get('correction_paid') and not result.get('correction_answered')
                    and warm['row']['events'][-1]['kind']!='point')
        cases.append(item)
    comparisons=[r['first_alert'] for r in cases]
    return dict(started_pairs=len(cases),planned_pairs=len(plan['cases']),
        actual_controls=data['actual_controls'],cpu_seconds=data['cpu_seconds'],wall_seconds=data['wall_seconds'],
        stopped=data.get('stopped'),totals=totals,cases=cases,
        protected_noalert_pairs=sum(not r['acted'] for r in comparisons),
        acted_warnings=sum(r['acted'] for r in comparisons),
        supported_acted_warnings=sum(r['acted'] and r.get('supported',False) for r in comparisons),
        unsupported_acted_warnings=sum(r['acted'] and not r.get('supported',False) for r in comparisons),
        wrong_warnings=sum(r['wrong_warning'] for r in comparisons),
        same_offer_paid_rescues=sum(r['same_offer_rescue'] for r in comparisons),
        same_offer_paid_answered_rescues=sum(r['paid_answered_rescue'] for r in comparisons),
        same_offer_losses=sum(r['same_offer_loss'] for r in comparisons),
        unsupported_action_losses=sum(r.get('unsupported_action_loss',False) for r in comparisons),
        qualification='Prechosen new release/seed streams, excluded from warning/body train/exam and initial motor training. Each pair actually begins from identical current treatment motor bank; both arms learn during play, only treatment carries. Early warning and paid-body field stay frozen. Full return totals after divergent branches are not independent same-arrival successes; only the first acted warning is matched for causal rescue. No-alert pairs require exact raw images, commands, events and learned NPZ. A capped point is not natural completion; unstarted roster entries are not failures.')


def report(development_only=False):
    result=dict(schema='tt177_final_audit_v1',development=stage_development(),
        development_protocol_sha256=_hash(dev.PLAN),development_receipt_sha256=_hash(dev.OUT))
    if not development_only:
        result['fresh']=stage_fresh()
        result['fresh_protocol_sha256']=_hash(fresh.PLAN);result['fresh_receipt_sha256']=_hash(fresh.OUT)
        result['total_actual_controls']=result['development']['actual_controls']+result['fresh']['actual_controls']
        result['total_cpu_seconds']=result['development']['cpu_seconds']+result['fresh']['cpu_seconds']
        result['total_wall_seconds']=result['development']['wall_seconds']+result['fresh']['wall_seconds']
        result['decision']=('A genuine same-incoming paid-and-answered rescue exists; report all controls, wrong alerts and limits before any broader promotion.'
            if result['fresh']['same_offer_paid_answered_rescues'] else
            'No new usable return skill demonstrated. Reject promotion; keep physical target-attainment proof separate from failure to improve real returned balls. No gains, threshold, duration or field sweep.')
    _write(dev.ROOT/('development-summary.json' if development_only else 'summary.json'),result)
    print('development physical target improvements',result['development']['position_improvements'])
    if not development_only:print('fresh paid+answered rescues',result['fresh']['same_offer_paid_answered_rescues'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--development-only',action='store_true')
    args=parser.parse_args();report(args.development_only)
