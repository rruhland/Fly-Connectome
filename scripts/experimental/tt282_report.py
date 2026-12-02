"""Count paired outcomes from immutable TT282 rollouts, without touching the actor."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .tt282_delayed_wing_choices import (BASE, MIN_RESOLVED, N, N_PAIR, OPTIONS, PAIRED, PLAN, RESULTS,
                                       ROOT, SIDES, Selector, checked, outgoing, status)
from .tt4_transfer_trial import _hash, _read, _write


def common_predictions(a,b):
    choices=[r['tt282']['choice'] for r in (a,b)]
    if not all(choices) or choices[1]['role'] not in OPTIONS:
        return None
    t=choices[0]['tick']
    if choices[1]['tick']!=t or choices[0]['optical']!=choices[1]['optical'] or a['actions'][:t]!=b['actions'][:t]:
        raise ValueError('Cannot compare predictive candidates after a different search state')
    names=('tick','bounced','contact_trials','legal_trials','chosen','prepare','robust','score')
    at_gate=[]; after=[]
    for r in (a,b):
        same=[n for n in r['searches'] if n['tick']==t]
        if len(same)!=1:
            raise ValueError('Comparison did not identify the exact first optical branch')
        at_gate.append({k:same[0].get(k) for k in names})
        after.append([{k:n.get(k) for k in names} for n in r['searches'] if t<n['tick']<=t+10])
    return dict(common_optical=choices[0]['optical'], identical_issued_commands_until=t,
                order=['incumbent',choices[1]['role']], common_first_search=at_gate, later_own_paths=after)


def report():
    p=checked()
    a,b=(_read(ROOT/(role+'.json.gz')) for role in ('mixed','incumbent'))
    if a['cards']!=p['assessment'] or b['cards']!=p['paired']['assessment'] or len(a['rows'])!=N or len(b['rows'])!=N_PAIR:
        raise ValueError('Await actual assigned pilot and paired controls')
    if (a['plan_sha256']!=_hash(PLAN)
            or b['plan_sha256']!=_hash(PAIRED)):
        raise ValueError('Raw archive mismatched the sealed rollouts')
    sel=Selector(); counts=defaultdict(Counter); pairs=[]
    for r in a['rows']:
        d=r['tt282']; out=d['public_outcome']; c=d['choice']
        sel.update(c,out)
        key=f"{c['context']}:{c['role']}" if c else 'no_gate'
        m=counts[key]
        m['episodes']+=1
        m['first_actual']+=int(out['first_far'])
        m['first_paid']+=int(out['first_own'])
        m['far2_opportunities']+=int(out['second_far'])
        m['next_paid']+=int(out['next_own'] is True)
        m['conditional_resolved']+=int(out['next_own'] is not None)
        m['altered_lookup_episodes']+=any(l['changed'] for l in d['lookups'])
        m['delayed_preference']+=bool(c and c['mode']=='delayed_preference')
        m['outcome_'+status(r)]+=1
    for c,x,y in zip(p['assessment'][:N_PAIR],b['rows'],a['rows'][:N_PAIR],strict=True):
        actual=[r['placements']['delivered'] for r in (x,y)]
        same=bool(all(actual) and BASE.incoming(x)==BASE.incoming(y))
        ox,oy=map(outgoing,(x,y))
        dx=(np.asarray(oy['out_xyz'])-np.asarray(ox['out_xyz'])).tolist() if ox and oy and ox['out_xyz'] and oy['out_xyz'] else None
        px,py=[r['tt282']['public_outcome'] for r in (x,y)]
        differing=BASE.first_diff(x,y)
        pairs.append(dict(id=c['id'],same_actual_opening=same,public_choice=y['tt282']['choice'],
                          first_distinct_command_tick=differing,scores=[px,py],
                          first_outgoing=[ox,oy],outgoing_velocity_delta_xyz_mps=dx,
                          terminations=[status(x),status(y)],common_search=common_predictions(x,y)))
    actual=[r for r in pairs if r['same_actual_opening']]
    eligible=[r for r in actual if r['public_choice'] and r['public_choice']['role'] in OPTIONS]
    changed=[r for r in eligible if r['first_distinct_command_tick'] is not None]
    first_counts=[sum(r['scores'][i]['first_own'] for r in actual) for i in (0,1)]
    first_gains=[r['id'] for r in actual if not r['scores'][0]['first_own'] and r['scores'][1]['first_own']]
    first_losses=[r['id'] for r in actual if r['scores'][0]['first_own'] and not r['scores'][1]['first_own']]
    brackets=dict(assigned=N_PAIR,exact_actual_first=len(actual),no_first_delivery=sum(
        not any(q['first_far'] for q in r['scores']) for r in pairs), eligible=len(eligible),
        changed_issued_commands=[r['id'] for r in changed], first_pay_counts=first_counts,
        first_pay_gains=first_gains,first_pay_losses=first_losses,
        second_pay_counts=[sum(r['scores'][i]['next_own'] is True for r in actual) for i in (0,1)],
        both_legal_changed_first_flight=[r['id'] for r in changed if all(q['first_own'] for q in r['scores'])
                                        and r['first_outgoing'][0]!=r['first_outgoing'][1]])
    totals={}
    for role,d in (('mixed',a),('incumbent',b)):
        pay=[r['tt282']['public_outcome'] for r in d['rows']]
        missed_reply=Counter(status(r) for r in d['rows']
                             if r['tt282']['public_outcome']['reason']=='missing_second_delivery')
        totals[role]=dict(games=len(pay),legal_first=sum(x['first_far'] for x in pay),
                          first_paid=sum(x['first_own'] for x in pay), answered=sum(x['second_far'] for x in pay),
                          paid_then_no_second=sum(missed_reply.values()),
                          far_fault_after_paddle_contact=missed_reply['far_fault_after_paddle_contact'],
                          far_fault_no_paddle_contact=missed_reply['far_fault_no_paddle_contact'],
                          conditional_resolved=sum(x['next_own'] is not None for x in pay),
                          consecutive=sum(x['next_own'] is True for x in pay),
                          censorship=dict(Counter(status(r) for r in d['rows'] if r['tt282']['public_outcome']['next_own'] is None)),
                          in_game_s=sum(r['tt243']['native_game_s'] for r in d['rows']),
                          cpu_s=sum(r['runtime_cpu_s'] for r in d['rows']))
    got={s:all(v['resolved']>=MIN_RESOLVED for v in sel.stats[s].values()) for s in SIDES}
    pilot_departures=[]
    for r in a['rows']:
        choice=r['tt282']['choice']
        if not choice or choice['role'] not in OPTIONS:
            continue
        arrives=r['placements']['delivered']
        pilot_departures.append(dict(id=r['shot']['id'],choice=choice,opening=BASE.incoming(r) if arrives else None,
                                     actual_sector=arrives[0]['selected_sector'] if arrives else None,
                                     signed_outgoing=outgoing(r),end=status(r)))
    print('TT282 counts',dict(counts),'coverage',got,flush=True)
    _write(RESULTS,dict(protocol=_hash(PLAN),analysis_sha256=_hash(Path(__file__)),raw_rollout_plans={'mixed':a['plan_sha256'],'incumbent':b['plan_sha256']},
                       policy_stats=sel.stats,pilot=dict(counts),paired=pairs,paired_summary=brackets,totals=totals,
                       pilot_departures=pilot_departures,
                       resolved_coverage_by_public_context=got,
                       no_confirmation_authorized=not any(got.values())))



if __name__=='__main__':
    report()
