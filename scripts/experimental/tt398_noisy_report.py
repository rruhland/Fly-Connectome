"""Grade the physical noisy demonstration source and complete independent pupils."""

from collections import Counter

import numpy as np

from . import tt398_noisy_teacher as d
from .tt356_surprise_report import first_diff
from .tt381_joint_height_report import ledger, summary
from .tt4_transfer_trial import _hash, _read, _write


def physical(c,r):
    return ledger(c,r)


def body(a,b):
    out=[]
    for c,x,y in zip(a['cards'],a['rows'],b['rows'],strict=True):
        z=y['tt398']; hit=first_diff(x,y); diag=dict(id=c['id'],first_changed_control=hit,changed=z['changed_controls'],
                                                  optical_active=z['active_controls'],change_rms=z['actual_rate_noise_rms'],
                                                  optical_x_span=z['active_optical_x_span'])
        if hit is not None:
            time=hit*d.pupil.DT+1e-9
            if [e for e in x['events'] if e['time']<=time]!=[e for e in y['events'] if e['time']<=time]:
                raise ValueError('Training role diverged before the first actual actuator difference')
            if not z['rows'][hit][4]:raise ValueError('First physical disturbance fell outside practice optical gate')
            q0=x['tt392']['q'];q1=[a[1] for a in z['rows']];clocks=[]
            for k in range(1,9):
                t=hit+k
                if t>=min(len(q0),len(q1)):break
                clocks.append(float(np.sqrt(np.mean((np.asarray(q0[t][:5])-q1[t][:5])**2))))
            diag['first_eight_q_divergence_rad']=clocks
        out.append(diag)
    return out


def pages(da,db):
    if da['cards']!=db['cards']:raise ValueError('Held parents not paired')
    out=[]
    for c,a,b in zip(da['cards'],da['rows'],db['rows'],strict=True):
        left,right=[{(q['leg'],q['actual_arrival_sha256']):q for q in physical(c,r)['observations'] if q['actual_delivered']}
                    for r in (a,b)]
        match=[]
        for key in sorted(left.keys()&right.keys()):
            q=[v[key] for v in (left,right)]
            match.append(dict(leg=key[0],arrival=key[1],paid=[v['actual_paid'] for v in q],
                              answered=[v['actual_powered_answer'] for v in q],result=[v['actual_near_result'] for v in q]))
        score=[[r['score']['learner'],r['score']['opponent']] for r in (a,b)]
        out.append(dict(id=c['id'],score=score,first_actual_command_change=first_diff(a,b),exact_actual_receipts=match,
                        ends=[r['tt287']['physical_terminal'] for r in (a,b)],
                        direct_cpu_s=[r['tt386']['decisions_after_camera_cpu_s'] for r in (a,b)]))
    return out


def report():
    p=d.seal(); fit=_read(d.FIT)
    if fit['protocol']!=_hash(d.PLAN):raise ValueError('The fits did not use the fixed dose')
    teach=[d.LAW.h.finished(f,d.N) for f in (d.clean.OUT,d.DIRTY)]
    held=[d.LAW.h.finished(d.tape(mode),d.N) for mode in d.MODES]
    for mode,doc in zip(d.MODES,held,strict=True):
        if ([c['id'] for c in doc['cards']]!=p['held_ids'] or fit['policy'][mode]!=_hash(d.policy(mode)) or
                any(r['tt386']['policy_sha256']!=fit['policy'][mode] or r['tt386']['candidate_rollouts'] or
                    r['tt386']['runtime_training_only_observer'] or r['planner'] or r['searches'] for r in doc['rows'])):
            raise ValueError('Invalid pure pupil benchmark or wrong policy')
    cc=body(*teach);pair=pages(*held); diffs=[b[0]-a[0] for z in pair for a,b in [z['score']]]; once=[]
    grads=Counter()
    for doc in held:
        once.append(summary([physical(c,r) for c,r in zip(doc['cards'],doc['rows'],strict=True)]))
    for q in pair:
        for z in q['exact_actual_receipts']:
            if z['paid'][0]!=z['paid'][1]:grads['new_paid' if z['paid'][1] else 'lost_paid']+=1
            if z['answered'][0]!=z['answered'][1]:grads['new_answered' if z['answered'][1] else 'lost_answered']+=1
    o=dict(protocol=_hash(d.PLAN),fit=_hash(d.FIT),paired_source_body=cc,teacher=[summary([physical(c,r) for c,r in
            zip(s['cards'],s['rows'],strict=True)]) for s in teach],held=once,paired_held=pair,
            paired_wins_losses_ties=[sum(v>0 for v in diffs),sum(v<0 for v in diffs),sum(v==0 for v in diffs)],
            paired_without_largest=sum(diffs)-max(diffs,key=abs),same_ball_outcome_changes=grads,
            fresh_holdout_tapes=[_hash(d.tape(mode)) for mode in d.MODES])
    _write(d.ROOT/'results.json',o)
    print('TT398 teacher totals', [z['total'] for z in o['teacher']], 'held', [(z['total'],z['median'],z['own']) for z in once],grads,flush=True)
    return o


if __name__=='__main__':report()
