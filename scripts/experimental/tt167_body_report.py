"""Recompute exactness and CPU attribution from the completed TT167 benchmark."""
from pathlib import Path

from .tt167_body_benchmark import ROOT,OUT,PLAN
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json


def report():
    doc=_read(OUT);plan=_read(PLAN)
    if not doc['complete'] or len(doc['rows'])!=4:
        raise ValueError('The complete preassigned ABBA comparison is required')
    if doc['protocol_sha256']!=_hash(PLAN):raise ValueError('Changed protocol')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):
        raise ValueError('Changed frozen source')
    rows=doc['rows'];reference=rows[0]
    audit=[]
    for row in rows:
        checks={key:digest_json(row['row'][key])==digest_json(reference['row'][key])
            for key in ('actions','events','placements','score','searches','memory','motor_audit')}
        checks.update({key:row[key]==reference[key] for key in
            ('rgb_sha256','body_state_sha256','retained_sha256')})
        checks['natural_end']=row['row']['events'][-1]['kind']=='point'
        checks['matched_nice5']=row['priority']==5
        checks['compiled_actual_use']=(row['compiled_body_calls']==len(row['row']['actions'])-1
            if row['mode']=='compiled' else row['compiled_body_calls']==0)
        if not all(checks.values()):raise ValueError(f'Lost declared equivalence: {checks}')
        audit.append(checks)
    totals={}
    for mode in ('ordinary','compiled'):
        selected=[r for r in rows if r['mode']==mode]
        controls=sum(len(r['row']['actions']) for r in selected)
        cpu=sum(r['cpu_seconds'] for r in selected)
        phases={name:sum(r['profile_cpu'][name] for r in selected)
            for name in reference['profile_cpu']}
        totals[mode]=dict(actual_controls=controls,actual_stereo_pairs=sum(r['profile_calls']['stereo'] for r in selected),
            own_returns=sum(r['row']['score']['learner'] for r in selected),
            reward_updates=sum(r['row']['planner']['updates'] for r in selected),
            credited_fragments=sum(r['row']['planner']['credited_fragments'] for r in selected),
            whole_cpu_seconds=cpu,cpu_ms_per_control=1000*cpu/controls,
            whole_wall_seconds=sum(r['wall_seconds'] for r in selected),
            component_cpu_seconds=phases,component_cpu_ms_per_control={name:1000*v/controls for name,v in phases.items()})
    pairs=[]
    for ordinary,compiled in ((rows[0],rows[1]),(rows[3],rows[2])):
        pairs.append(dict(ordinary_index=ordinary['index'],compiled_index=compiled['index'],
            ordinary_cpu=ordinary['cpu_seconds'],compiled_cpu=compiled['cpu_seconds'],
            reduction_fraction=1.-compiled['cpu_seconds']/ordinary['cpu_seconds']))
    gain=1.-totals['compiled']['whole_cpu_seconds']/totals['ordinary']['whole_cpu_seconds']
    body_gain=1.-totals['compiled']['component_cpu_seconds']['body']/totals['ordinary']['component_cpu_seconds']['body']
    body_saving=totals['ordinary']['component_cpu_seconds']['body']-totals['compiled']['component_cpu_seconds']['body']
    confirmed=gain>0 and all(p['reduction_fraction']>0 for p in pairs) and body_gain>0
    result=dict(schema='tt167_body_full_game_report_v1',protocol_sha256=_hash(PLAN),
        paired_receipt_sha256=_hash(OUT),selected_release=plan['card']['id'],selected_index=plan['index'],
        whole_game_audits=audit,totals=totals,counterbalanced_pairs=pairs,
        cpu_reduction_fraction=gain,body_cpu_reduction_fraction=body_gain,
        directly_measured_body_cpu_saving=body_saving,
        directly_measured_body_saving_fraction_of_ordinary=body_saving/totals['ordinary']['whole_cpu_seconds'],
        faster_in_both_pairs=confirmed,
        clocks='Process CPU seconds, each arm same nice5 worker, subtract separately measured RGB/body hash cost. Ordinary learning updates remain in clock. Wall includes hashing and shared-host waits; one-time library build and actor/renderer setup are separate. Components are nested: opponent is included in plant_exchange. The compiler child CPU is outside the parent process_time compile clock.',
        actual_control_ticks=doc['actual_control_ticks'],
        simulation='Ordinary fixed384x288 stereo at30 simulated Hz, own joint commands at60 simulated Hz,8 unchanged solver steps/control. No real-time pacing;16.667ms is simulated control duration, not measured wall rate.',
        qualification='One held complete ordinary point, two timing repeats/mode, all from the same frozen initial bank followed by actual within-game reward updates. No fresh policy-performance cohort or broad season speed guarantee.',
        protocol_erratum='Nominal audit used all133 saved public packets (1056 solver steps/arm), not the132 estimated in protocol prose. There were zero actual plant steps in that audit.',
        recommendation=('Opt-in candidate: exact on this complete ordinary point and measured faster in both counterbalanced pairs. Keep default/active jobs unchanged; whole-loop saving remains bounded by the small body component.'
            if confirmed else 'Do not promote: the full ordinary-game comparison did not demonstrate a consistent whole-loop CPU gain. Keep exact component result as a bounded negative speed experiment; no further tuning.'))
    _write(ROOT/'summary.json',result)
    print('whole CPU reduction',gain,'body reduction',body_gain,'both pairs',confirmed)


if __name__=='__main__':report()
