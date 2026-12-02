"""Grade complete TT415 paired learning and frozen expert comparisons."""

from collections import Counter

import numpy as np

from . import tt415_student_choices as d
from .tt356_surprise_report import first_diff
from .tt381_joint_height_report import ledger, summary
from .tt4_transfer_trial import _hash, _read, _write


def compare(a,b):
    scores=[]; pairs=[]; counts=Counter()
    for x,y in zip(a['rows'],b['rows'],strict=True):
        if x['shot']!=y['shot']:raise ValueError('Different physical measured ball')
        by=[]
        for r in (x,y):
            shots=r['placements']['delivered']; next_set={o['leg'] for o in shots}
            by.append({(o['leg'],d.LAW.h.arrival(r['events'],o)):(o['near_contact'] is not None, bool(o['near_landed']),
                         bool(o['near_landed']) and o['leg']+1 in next_set) for o in shots})
        matches=[]
        for k in sorted(by[0].keys()&by[1].keys()):
            one,two=(z[k] for z in by);counts['exact']+=1
            counts['new_paid']+=(not one[1]) and two[1];counts['lost_paid']+=one[1] and not two[1]
            counts['new_powered']+=(not one[1]) and two[2];counts['lost_powered']+=one[2] and not two[1]
            matches.append(dict(leg=k[0],arrived=k[1],old=list(one),learnt=list(two)))
        score=[r['score']['learner'] for r in (x,y)];scores.append(score);delta=first_diff(x,y)
        choices=y['tt415']['choices']; applied=next((t for t in choices if t['option']),None)
        if any(not d.opt_in(t['x']) for t in choices):raise ValueError('Choice before the real public optical approach')
        role=x['tt415']['role']
        if role=='lateral' and delta is not None and (applied is None or applied['tick']>delta):
            raise ValueError('New readout moved the primary controller before its first actual public intervention')
        pairs.append(dict(id=x['shot']['id'],first_control_change=delta,own_scores=score,matches=matches,
                          roster_choices=choices,natural_end=[r['tt287']['physical_terminal'] for r in (x,y)]))
    diff=np.diff(scores,axis=1)[:,0]
    return dict(counts=counts,pairs=pairs,paired_wins_losses_ties=[int(sum(diff>0)),int(sum(diff<0)),int(sum(diff==0))],
                delta_without_largest=int(diff.sum()-diff[np.argmax(abs(diff))]))


def report():
    p=d.seal(); f=d.fit(); parts={}; studies={}; role_paths={}
    for role in ('lateral','early','learned'):
        file=d.ROOT/f'held-{role}.json.gz';role_paths[role]=_hash(file); q=d.LAW.h.finished(file,d.N_HELD)
        if q['cards']!=p['decks']['held']['assessment'] or any(r['tt415']['role']!=role or r['tt415']['protocol']!=_hash(d.PLAN) or
               r['tt386']['candidate_rollouts'] or r['tt386']['runtime_training_only_observer'] or r['searches'] or r['planner'] for r in q['rows']):
            raise ValueError('Fresh full results are not the original two strong experts and policy alone')
        parts[role]=q; studies[role]=summary([ledger(c,r) for c,r in zip(q['cards'],q['rows'],strict=True)])
    pairs={k:compare(parts[k],parts['learned']) for k in ('lateral','early')}
    better=max(('lateral','early'),key=lambda k:(studies[k]['median'],studies[k]['at_least_five'],studies[k]['total'][0]))
    published=np.asarray(f['payoff']); xx=np.asarray(f['features']);gg=np.asarray(f['groups']); delta=np.asarray(f['delta']); chosen=[]
    for j in range(len(xx)):
        train=gg!=gg[j]; chosen.append(d.Fit(dict(features=xx[train],delta=delta[train])).read(xx[j])[0])
    actual=published[np.arange(len(chosen)),chosen]; ordered=_read(d.SOURCE)['games']; baselines={}
    for j,label in enumerate(('lateral','early')):
        played=[r for r in ordered if r['source_role']==j]; baselines[label]=dict(games=len(played),
              actual_own_far=np.sum([r['source_scores'] for r in played],axis=0).tolist(),
              distinct_cut_attempts=sum(len(r['examples']) for r in played))
    held_choices=[v for r in parts['learned']['rows'] for v in r['tt415']['choices']]
    commands=Counter()
    for r in parts['learned']['rows']:commands.update(r['tt386']['readouts'])
    result_activation=dict(real_public_decisions=len(held_choices),selected_alternate=sum(v['option'] for v in held_choices),
                           issued_commands=commands,maximum_local_estimated_difference=max((v['difference'] for v in held_choices),default=None),
                           games_with_real_control_change=sum(q['first_control_change'] is not None for q in pairs['lateral']['pairs']))
    data=dict(protocol=_hash(d.PLAN),paired=pairs,held=studies,stronger_expert_by_median_then_five_then_total=better,
            actual_held_public_activation=result_activation,
             source=dict(games=len(ordered),actual_pairs=len(xx),distinct_source_releases=len(np.unique(gg)),
                         physically_paid_in_fixed_branches=published.sum(0).tolist(),exact_different_choices=int(np.sum(delta!=0)),
                         alternate_exact_gains=int(sum(delta>0)),alternate_exact_losses=int(sum(delta<0)),
                         relative_native_labels=f['counts'],physically_resolved_by_chronological_source=baselines,
                         paid_release_excluded=[int(published[:,0].sum()),int(actual.sum())],
                         labeled_choice_count=sum(chosen),training_cpu_s=f['source_cpu_s'],course=_hash(d.SOURCE)),
             held_hashes=role_paths)
    _write(d.ROOT/'results.json',data)
    print('TT415 complete actual routine',[(k,v['total'],v['median'],v['at_least_five']) for k,v in studies.items()],
          'stronger',better,'same incoming',pairs[better]['counts'],'training',data['source'],flush=True)
    return data


if __name__=='__main__':report()
