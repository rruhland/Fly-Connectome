"""Report achieved directions, actual full games, matched arrivals and teacher withdrawal."""
from collections import Counter
from itertools import combinations

import numpy as np

from . import tt416_intent_practice as t, tt416_intent_policy as model
from .tt381_joint_height_report import ledger, summary
from .tt391_residual_report import paired
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.seal();f=model.fit();traces=[_read(t.ROOT/f'acquisition-{i}.json.gz') for i in (0,1)]
    timing=sum(s['actual_process_s'] for h in traces for s in h['batches'])
    case=[c for s in f['all_results'] for c in [s]]
    spans=[]
    for c in case:
        if len(c['physical_pairs']):
            goals=[r['achieved'] for r in c['branches'] if r['achieved'] is not None and r['answered']]
            if len(goals)>1:spans.append(dict(id=c['id'],leg=c['leg'],actual_x_span_m=float(np.ptp(np.array(goals)[:,0]))))
    ach=dict(motor_learning_process_cpu_s=timing,original_real_cases=len(case),all_variant_results=case,
             powered_actual_lateral_span=spans,actual_goal_counts=f['counts'],grade_connect=f['gate'])
    r=dict(protocol=_hash(t.PLAN),fit_receipt=_hash(model.FIT),actual_teacher_acquisition=ach)
    if f['advance']:
        d={};m={};src={};stats={};picks={}
        for k in ('base','learned'):
            path=t.ROOT/f'wide-{k}.json.gz';v=t.L.h.finished(path,t.N);src[str(path)]=_hash(path);d[k]=v
            expect=f['model_sha256'] if k=='learned' else _hash(t.ORIGIN)
            if v['cards']!=p['decks']['wide']['assessment'] or any(r['tt386']['policy_sha256']!=expect or r['searches']
                    or r['planner'] or r['tt386']['candidate_rollouts'] or r['tt386']['runtime_training_only_observer'] for r in v['rows']):
                raise ValueError('Teacher not withdrawn or unmatched independent native cards')
            raw=[ledger(c,r) for c,r in zip(v['cards'],v['rows'],strict=True)]
            stats[k]=summary(raw)
            picks[k]=[dict(id=r['shot']['id'],selected=r['tt416']['public_goal_choice'],
                           issued_role_ticks=r['tt386']['readouts'],
                           decisions_after_camera_cpu_s=r['tt386']['decisions_after_camera_cpu_s']) for r in v['rows']]
        for a,b in zip(d['base']['rows'],d['learned']['rows'],strict=True):
            n=min(len(a['actions']),len(b['actions']))
            q=np.abs(np.array(a['actions'][:n])-b['actions'][:n]);q=q.max(1) if n else np.zeros(0)
            m[str(a['shot']['id'])]=dict(n_matched_controls=n,changed_gt_dot02=int(sum(q>.02)),max_abs=float(q.max(initial=0.)),
                         first_changed_gt_dot02=int(np.flatnonzero(q>.02)[0]) if np.any(q>.02) else None)
        r['fresh_full_mixed']=dict(roles=stats,comparators=src,observed_goal_policy=picks,signed_motor_differences=m,
                                 matched_half_flights=paired(d['base'],d['learned']))
        print('TT416 full native',[(k,v['total'],v['median'],v['own']) for k,v in stats.items()],flush=True)
    else:
        r['fresh_full_mixed']='Unopened: too few real achieved and answered distinct alternative departures'
    _write(t.ROOT/'results.json',r)


if __name__=='__main__':run()
