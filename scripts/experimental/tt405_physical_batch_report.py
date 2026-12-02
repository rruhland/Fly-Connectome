"""Report exact throughput, actually paid training and whole-game transfer."""

from collections import Counter

import numpy as np

from . import tt405_physical_batch as d
from .tt356_surprise_report import first_diff
from .tt381_joint_height_report import ledger, summary
from .tt4_transfer_trial import _hash, _read, _write


def report():
    p=d.seal(); proof=_read(d.PROOF); course=_read(d.COURSE); fit=_read(d.MODEL)
    paths=[d.ROOT/f'{mode}.json.gz' for mode in ('blank','learned')]
    a,b=[d.LAW.h.finished(z,len(p['held'])) for z in paths]
    if a['cards']!=b['cards'] or [c['id'] for c in a['cards']]!=p['held'] or fit['course']!=_hash(d.COURSE):
        raise ValueError('Whole-game comparison or rated training altered')
    held=[]; variations=Counter()
    for doc in (a,b):
        for r in doc['rows']:
            if any((r['planner'],r['searches'],r['tt386']['candidate_rollouts'],r['tt386']['runtime_training_only_observer'])):
                raise ValueError('Near actor used private planner or training state at held deployment')
        held.append(summary([ledger(c,r) for c,r in zip(doc['cards'],doc['rows'],strict=True)]))
    for k,(c,x,y) in enumerate(zip(a['cards'],a['rows'],b['rows'],strict=True)):
        sides=[{(q['leg'],q['actual_arrival_sha256']):q for q in p['rows'][k]['observations'] if q['actual_delivered']} for p in held]
        matched=[]
        for id in sorted(sides[0].keys()&sides[1].keys()):
            f,g=[z[id] for z in sides]
            p0,p1=f['actual_paid'],g['actual_paid'];f0,f1=f['actual_powered_answer'],g['actual_powered_answer'];
            variations['actual_exact']+=1
            variations['new_paid']+=not p0 and p1;variations['lost_paid']+=p0 and not p1
            variations['new_powered']+=not p0 and f1;variations['lost_powered']+=f0 and not p1
            matched.append(dict(leg=id[0],arrival=id[1],paid=[p0,p1],answered=[f0,f1]))
        diff=first_diff(x,y)
        if diff is None and x['events']!=y['events']:raise ValueError('Identical whole points did not follow identical physics')
        held[0]['rows'][k]['paired_digest']=dict(id=c['id'],first_control_change=diff,exact_same_incoming=matched,
                                                 picks=[r['tt405']['picks'] for r in (x,y)])
    delta=np.asarray(held[1]['own'])-np.asarray(held[0]['own']); value=np.asarray(fit['payoff']); x=np.asarray(fit['features']);
    controls=np.sum([[w['ticks'] for w in q['branches']] for r in course['games'] for q in r['active']],axis=0).tolist()
    gg=np.asarray(fit['release']); selected=[]
    for j in range(len(value)):
        use=gg!=gg[j]; model=d.Local(dict(features=x[use],payoff=value[use])); selected.append(d.ALPHAS.index(model.alpha(x[j])))
    cv=value[np.arange(len(value)),selected]; counts=Counter(selected)
    labels=dict(cuts=len(value),separate_releases=len(set(fit['release'])),attempts=sum(3*len(r['active']) for r in course['games']),
                real_rewards_by_alpha=value.sum(axis=0).tolist(),reward_positive_on_any=int(np.any(value==1,axis=1).sum()),
                leave_one_release_out=dict(chosen_alpha_counts=[counts[j] for j in range(3)],
                    payments_blank_and_trained=[int(value[:,0].sum()),int(cv.sum())],
                    exact_paid_gains=int(np.sum(cv>value[:,0])),exact_paid_losses=int(np.sum(cv<value[:,0]))),
                fitted_optical_x_span_m=(d.SCALE[0]*np.array([x[:,0].min(),x[:,0].max()])).tolist(),controls=controls,
                summed_per_game_cpu_wall=np.sum([r['total_s'] for r in course['games']],axis=0).tolist(),
                summed_native_prefix_cpu_wall=np.sum([r['prep_s'] for r in course['games']],axis=0).tolist(),status=fit['statuses'])
    out=dict(protocol=_hash(d.PLAN),proof=proof,actual_training=labels,held=held,paired_without_largest=int(delta.sum()-delta[np.argmax(abs(delta))]),
             wins_losses_ties=[int(np.sum(delta>0)),int(np.sum(delta<0)),int(np.sum(delta==0))],exact_physical_receipts=variations,
             tapes=[_hash(f) for f in paths])
    _write(d.ROOT/'results.json',out)
    print('TT405 throughput',proof['gain'],'labels',labels,'held',[(z['total'],z['median']) for z in held],variations,flush=True)
    return out


if __name__=='__main__':report()
