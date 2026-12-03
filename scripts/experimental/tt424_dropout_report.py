"""Grade factual teacher authority, true withdrawal and resources at first support loss."""
from collections import Counter

import numpy as np

from . import tt424_support_dropout as t
from .tt4_transfer_trial import _hash,_read,_write


def credit(case,trial):
    """Distinguish a new pupil-completed powered return from extra teacher-only motion."""
    return (not case['prior_actual_paid'] and bool(trial['pulse_changed_clocks'])
            and trial['physical_contact_after_withdrawal'] and trial['actual_paid'] and trial['actual_powered'])


def report():
    p=t.seal();d=_read(t.PRACTICE);source=[_read(x) for x in t.SOURCES]
    if d['protocol_sha256']!=_hash(t.PLAN) or [x['case'] for x in d['cases']]!=p['cases']:
        raise ValueError('All original physical probes must finish or be explicitly missing')
    summary=[]; C=Counter()
    for x in d['cases']:
        c=x['case'];a=x['intervention']
        row=source[c['source']]['rows'][c['index']]
        t0=c['tick'];withdrawal=t0+t.FIRST_TICKS;end=next((v for v in a['actual_commands'] if v['tick']==withdrawal),None)
        body=None
        if end and withdrawal<len(row['tt386']['sensor']):
            body=float(np.linalg.norm(np.asarray(end['q'])-row['tt386']['sensor'][withdrawal][2]))
        actual_touch=a['actual_touch'];training_only_touch=actual_touch is not None and not a['physical_contact_after_withdrawal']
        reentry=[v['tick'] for v in a['actual_commands'] if not v['near_teacher'] and v['rate_distance'] is not None
                 and v['rate_distance']<=1.85 and (actual_touch is None or v['tick']*t.MP.DT<actual_touch['time'])]
        new=credit(c,a);lost=bool(c['prior_actual_answered'] and not a['actual_powered'])
        C.update({'all':1,'prior_untouched_or_unpaid':not c['prior_actual_paid'],'prior_paid':c['prior_actual_paid'],
                  'physically_changed_pulse':bool(a['pulse_changed_clocks']),'pupil_contact_after_withdrawal':a['physical_contact_after_withdrawal'],
                  'actually_paid':a['actual_paid'],'actually_powered':a['actual_powered'],'teacher_only_touch':training_only_touch,
                  'new_paid_powered_after_withdrawal':new,'protected_lost':lost,'reentered_control_support_before_contact':bool(reentry),
                  'eligible_far_delivery_failure':a['actual_paid'] and not a['actual_powered'] and a['stop']=='natural-end',
                  'native_timeout_or_cap':a['stop']=='censored-bound'})
        summary.append(dict(id=c['id'],leg=c['leg'],old_paid=c['prior_actual_paid'],old_answered=c['prior_actual_answered'],
                 public_support_distance=c['distance'],inward_cue=c['packet'],native_receipt=a['original_receipt'],
                 command_authority_ticks=a['pulse_changed_clocks'],raw_joint_change_at_withdrawal_rad=body,
                 native_new_contact_xyz=None if actual_touch is None else actual_touch['ball'],
                 native_new_contact_after_withdrawal=a['physical_contact_after_withdrawal'],new_answered=a['actual_powered'],
                 recovered_actuator_support=bool(reentry),first_recovery_clock=reentry[0] if reentry else None,
                 actual_paid=a['actual_paid'],powered_rescue=new,lost_paid_control=lost,stop=a['stop'],
                 achieved_optical=a['actual_public_goal_departure'],process_cpu_s=x['cpu_s']))
    advance=bool(C['new_paid_powered_after_withdrawal']>=2 and C['protected_lost']==0)
    result=dict(plan=_hash(t.PLAN),record=_hash(t.PRACTICE),authority=C,per_physical_probe=summary,
                advance=advance,physical_scout_only=not advance)
    _write(t.ROOT/'results.json',result)
    print('TT424 result',dict(C),'advance',advance,flush=True)
    for r in summary:
        print(r['id'],r['leg'],r['old_paid'],r['actual_paid'],r['new_answered'],
              r['native_new_contact_after_withdrawal'],r['raw_joint_change_at_withdrawal_rad'],r['recovered_actuator_support'],flush=True)
    return result


if __name__=='__main__':
    report()
