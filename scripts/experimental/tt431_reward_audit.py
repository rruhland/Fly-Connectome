"""Audit exact physical feedback rollouts and write a compact trial ledger."""
from collections import Counter

import numpy as np

from . import tt431_reward_feedback as t, tt431_secondary_promotion as s
from .tt4_transfer_trial import _hash,_read,_write


def rollouts():
    p=t.seal();b=_read(t.BEST);pin=_hash(t.PLAN);zero=t.ROOT/'zero-physical.json.gz'
    if b['protocol']!=pin or b['zero_sha256']!=_hash(zero) or not b['full_course']:
        raise ValueError('Not the completed native optimization')
    z=_read(zero);cases=p['source_roles']['train']+p['source_roles']['validate'];n=len(p['source_roles']['train'])
    t.zero_parity(cases,z['rows']); orig={q['id']:v for q,v in zip(cases,z['rows'],strict=True)}
    dev=p['source_roles']['validate'];summary=[];all_=Counter();tested=set()
    for x in b['generations']:
        g=x['g'];f=t.ROOT/f'generation-{g}.json.gz';d=_read(f)
        if x['sha256']!=_hash(f) or d['protocol']!=pin:raise ValueError('Missing physical generation evidence')
        m=d['physical'];src=d['roster'];valid=d['validation']
        if len(m)!=t.MEMBERS or any(len(v)!=4 for v in m):
            raise ValueError('Changed population count or whole native incoming batch')
        for j,q in enumerate(src):
            choices=[v[j] for v in m]
            if not all(v['arrival']==q['input_sha256'] and v['arrival']==orig[q['id']]['arrival'] for v in choices):
                raise ValueError('Rank compared two different physical incoming balls')
            tested.add(q['id']);all_['unique_commands_per_batch_start_sum']+=len({v['command_sha256'] for v in choices})
            all_['fixed_batch_start_instances']+=1
        if g==1:
            for i in (0,t.MEMBERS-1):
                for q,v in zip(src,m[i],strict=True):
                    f0=orig[q['id']]
                    if v['command_sha256']!=f0['command_sha256'] or v['events']!=f0['events']:
                        raise ValueError('Zero control cannot reproduce the same physical continuation')
        def tally(items,part):
            all_[part+'_branches']+=len(items);all_[part+'_censored']+=sum(v['censored'] for v in items)
            all_[part+'_legal']+=sum(v['paid'] for v in items);all_[part+'_powered']+=sum(v['answer'] for v in items)
            all_[part+'_authority_over_.1']+=sum(v['max_rate_delta']>.1 for v in items)
            all_[part+'_control_clocks']+=sum(v['control_clocks'] for v in items)
            all_[part+'_changed_clocks']+=sum(v['changed_clocks'] for v in items)
        for row in m:tally(row,'population')
        if not all(v['arrival']==q['input_sha256'] for q,v in zip(dev,valid,strict=True)):
            raise ValueError('Validation changed actual physical input')
        tally(valid,'validation')
        a0=d['ranked_elite'][0];winner=m[a0]
        vv=[dict(id=q['id'],leg=q['leg'],before=orig[q['id']]['answer'],candidate=v['answer'],
                 archive_paid=orig[q['id']]['paid'],candidate_paid=v['paid'],censored=v['censored'],
                 onset_camera=q['optical'],actual_touch=v['touch'],actual_optical_label=v['outgoing_optical'])
            for q,v in zip(dev,valid,strict=True)]
        cpu=sum(v['cpu_s'] for group in [*m,valid] for v in group)
        summary.append(dict(generation=g,actual_batch=[(q['id'],q['leg']) for q in src],
                            best_actual_legal=sum(v['paid'] for v in winner),best_actual_powered=sum(v['answer'] for v in winner),
                            best_fit=d['fitness'][a0],fixed_validation=d['against_original'],fixed_validation_items=vv,
                            promoted=d['promoted'],actual_evaluation_cpu_s=cpu,wall_s=d['wall_s']))
    decision=s.choose();a=[v for g in b['generations'] for v in np.asarray(_read(t.ROOT/f'generation-{g["g"]}.json.gz')['weights'])]
    report=dict(protocol=pin,decision=decision,native_rollouts=dict(all_),found_train_releases=sorted(tested),
                num_distinct_sampled_maps=len({u.tobytes() for u in a}),
                initial_validation_baseline_paid=sum(v['paid'] for v in z['rows'][n:]),
                initial_validation_baseline_answer=sum(v['answer'] for v in z['rows'][n:]),
                baseline_branch_cpu_s=sum(v['cpu_s'] for v in z['rows']),
                generation_details=summary,total_actual_branch_cpu_s=sum(v['actual_evaluation_cpu_s'] for v in summary))
    _write(t.ROOT/'audited-rollouts.json',report)
    return report


if __name__=='__main__':rollouts()
