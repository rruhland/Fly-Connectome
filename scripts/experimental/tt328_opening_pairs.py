"""Disentangle exact opening payment changes from conditional later trajectories."""
from collections import Counter

import numpy as np

from . import tt328_continuous_feedback as trial
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash,_write


def departure(row,offer):
    hit=offer['near_contact']
    return next(e for e in row['events'] if e['kind']=='separation' and e.get('collider')=='learner_racket'
                and e['time']>=hit['time'])


def run():
    p=trial.checked(); d={r:trial.finished(r) for r in ('stock','feedback')}
    counters=Counter(); condition={r:Counter() for r in d}; rows=[]
    for c,a,b in zip(p['assessment'],d['stock']['rows'],d['feedback']['rows'],strict=True):
        offers=[r['placements']['delivered'] for r in (a,b)]; o=[q[0] if q else None for q in offers]
        receipts=[arrival(r['events'],x) if x else None for r,x in zip((a,b),o,strict=True)]
        first_match=receipts[0] is not None and receipts[0]==receipts[1]
        touches=[bool(x and x['near_contact']) for x in o]; paid=[bool(x and x['near_landed']) for x in o]
        both_made_first=first_match and all(paid)
        vout=[departure(r,x) for r,x in zip((a,b),o,strict=True)] if both_made_first else []
        change=(float(np.linalg.norm(np.asarray(vout[0]['velocity'])-vout[1]['velocity'])) if vout else None)
        pairs=trial.STOCK.same_offers(a,b);shared_later=[x for x in pairs if x['before_leg'] or x['after_leg']]
        counters['paired_first_physical_offers']+=first_match
        counters['shared_no_first_offer']+=receipts==[None,None]
        counters['different_first_or_one_missing']+=bool(not first_match and receipts!=[None,None])
        counters['both_paid_same_first']+=both_made_first
        counters['both_missed_same_first']+=first_match and not any(paid)
        counters['first_pay_rescue']+=first_match and paid==[False,True]
        counters['first_pay_loss']+=first_match and paid==[True,False]
        counters['first_new_touch']+=first_match and touches==[False,True]
        counters['first_lost_touch']+=first_match and touches==[True,False]
        counters['both_paid_first_but_outbound_changed']+=bool(vout and digest_json(vout[0])!=digest_json(vout[1]))
        counters['both_paid_first_and_both_had_following_offer']+=both_made_first and all(len(xs)>1 for xs in offers)
        counters['later_physically_matched_offers']+=len(shared_later)
        for r,oo in zip(d,offers,strict=True):
            for x in oo[1:]:condition[r]['paid' if x['near_landed'] else 'touched_fault' if x['near_contact'] else 'no_touch']+=1
        rows.append(dict(id=c['id'],matched_first=first_match,first_actual_digests=receipts,first_touch=touches,first_paid=paid,
                         first_outbound_after_both_paid=vout,first_outbound_velocity_delta_mps=change,
                         counts=[[r['score']['learner'],r['score']['opponent']] for r in (a,b)],
                         exact_later=shared_later))
    path=trial.ROOT/'opening-pairs.json'
    _write(path,dict(plan_sha256=_hash(trial.PLAN),counts=dict(counters),
                    realized_conditional_later=[dict(role=k,counts=dict(v)) for k,v in condition.items()],rows=rows))
    print(dict(counters),flush=True)


if __name__=='__main__':
    run()
