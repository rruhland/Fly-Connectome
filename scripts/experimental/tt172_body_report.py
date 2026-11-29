"""Audit physical authority, target direction, and payments from sealed TT172."""
from pathlib import Path

import numpy as np

from . import tt172_early_body as model
from .tt172_body_trial import PLAN,OUT,SOURCE
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json


def report():
    plan=_read(PLAN);data=_read(OUT);source=_read(SOURCE)
    if not data['complete']:raise ValueError('Incomplete physical assessment')
    if data['protocol_sha256']!=_hash(PLAN):raise ValueError('Changed assessment protocol')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):raise ValueError('Changed frozen source')
    with np.load(model.FIT) as f:
        mean,scale,paid,duration=f['mean'],f['scale'],f['paid'],float(f['duration'])
    cases=[]
    for record in data['rows']:
        case=record['case'];cold,warm=[record['arms'][k] for k in ('stock','correction')]
        old=source['rows'][case['index']]
        if cold['row']['actions']!=old['actions'][:len(cold['row']['actions'])]:
            raise ValueError('Old ordinary action prefix mismatch')
        gate=next(g for g in warm['gates'] if g['acted'])
        start=gate['tick'];stop=warm['handoff']['tick']
        expected=case['expected_gate']
        if any(gate[k]!=expected[k] for k in ('tick','ball','q','lag')):
            raise ValueError('Actual warning cue differs from frozen source')
        if cold['row']['actions'][:start]!=warm['row']['actions'][:start]:
            raise ValueError('Changed an action before the public warning')
        z=np.r_[gate['ball'],gate['q'],gate['lag']]
        features=np.r_[1.,np.clip((z-mean)/scale,-4.,4.)]
        target=np.asarray(gate['q'])+duration*(features@paid)
        endpoint=min(start+model.WINDOW,len(cold['observations'])-1,len(warm['observations'])-1)
        limits=min(stop+1,len(cold['observations']),len(warm['observations']))
        early=np.asarray([np.asarray(warm['observations'][t]['q'])-cold['observations'][t]['q']
                          for t in range(start,limits)])
        errors={}
        for label,tick in [('actual_handoff',stop),('training_median_clock',endpoint)]:
            errors[label]={name:float(np.linalg.norm(np.asarray(arm['observations'][tick]['q'][:5])-target))
                for name,arm in [('stock',cold),('correction',warm)]}
        offers=[next(v for v in arm['row']['placements']['delivered'] if v['leg']==case['leg']) for arm in (cold,warm)]
        same={k:digest_json(offers[0][k])==digest_json(offers[1][k]) for k in ('far_contact','near_bounce','receive_line')}
        if not all(same.values()):raise ValueError('Different actual incoming ball')
        cases.append(dict(release=case['card']['id'],source_index=case['index'],leg=case['leg'],
            original_paid=case['diagnostic_original_paid'],warning=gate['warning'],gate_tick=start,
            exact_stock_source=True,exact_warning_inputs=True,exact_incoming=same,
            first_different_control=record['contrast']['first_different_control'],
            handoff=warm['handoff'],maximum_prehandoff_encoder_change_rad=float(np.max(abs(early))),
            maximum_window_command_change=record['contrast']['maximum_early_command_separation'],
            fitted_paid_endpoint=target.tolist(),endpoint_distance_rad=errors,
            cold_paid=bool(offers[0]['near_landed']),correction_paid=bool(offers[1]['near_landed']),
            contacts={name:arm.get('near_contact') for name,arm in zip(('stock','correction'),offers,strict=True)},
            actual_controls={name:len(arm['row']['actions']) for name,arm in [('stock',cold),('correction',warm)]}))
    result=dict(schema='tt172_early_body_final_audit_v1',protocol_sha256=_hash(PLAN),receipt_sha256=_hash(OUT),
        cases=cases,actual_controls=data['actual_controls'],cpu_seconds=data['cpu_seconds'],wall_seconds=data['wall_seconds'],
        cold_paid=sum(r['cold_paid'] for r in cases),correction_paid=sum(r['correction_paid'] for r in cases),
        same_incoming_rescues=sum(r['correction_paid'] and not r['cold_paid'] for r in cases),
        same_incoming_losses=sum(r['cold_paid'] and not r['correction_paid'] for r in cases),
        handoff_target_distance_reductions=sum(r['endpoint_distance_rad']['actual_handoff']['correction']<r['endpoint_distance_rad']['actual_handoff']['stock'] for r in cases),
        median_clock_target_distance_reductions=sum(r['endpoint_distance_rad']['training_median_clock']['correction']<r['endpoint_distance_rad']['training_median_clock']['stock'] for r in cases),
        training='318 observed .65-to-.25 transitions,274 actual paid/44 missed. Fixed body velocity regressions, ordinary scalar reward labels, no backprop or stroke tapes. The action field stays frozen during this assessment; normal late motor memory learns actual returned trajectories.',
        interpretation='Real early motion authority and exact warning/source parity, but zero new paid returns. The additive paid-minus-failed velocity contrast did not consistently bring the actual body closer to the fitted paid endpoint: ordinary current control is not the fitted average failed continuation. This is a first-stage control-direction failure, not a negative finding about available warning lead or attainable early motion.',
        decision='Reject this additive field for deployment. No threshold, gain, radius, duration or target-refit sweep. A separately declared closed-loop endpoint servo must first prove physical target attainment before new game qualification.',
        scope='Five already known warning opportunities on train-release-disjoint held courses, with three first-offer misses, one false warning and one slow optical warning. A mechanism falsifier, not fresh generalization. All fixed outcomes and prefix replay costs count. Body native truth and outcome labels are evaluator-only; actor uses standard30Hz RGB,60Hz own q and issued refs plus own scalar hit history.')
    _write(model.ROOT/'summary.json',result)
    print('same-ball rescues',result['same_incoming_rescues'],'losses',result['same_incoming_losses'],
        'target improved at handoff',result['handoff_target_distance_reductions'],'of',len(cases))


if __name__=='__main__':report()
