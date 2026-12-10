"""Action-only and public stock-command proof of the first genuine new following return."""
from argparse import ArgumentParser
from contextlib import closing
from math import ceil
from unittest.mock import patch
from . import tt532_protected_selector as A,tt528_continuation_witness as native
from .tt37_opponent_audit import CourtClearance
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

OUT=A.ROOT/'fresh-continuation-proof.json'

def label_stock(point,r):
    """Derive the comparison time range from the ordinary point's official stamps."""
    scores=point['counted_times']; outcomes=rally_outcomes(point['events'])
    if len(outcomes)<=r or not outcomes[r-1]['legal']:raise ValueError('No genuine same-point subsequent stock offer')
    def clock(t):return ceil(60*t-1.e-8)-1
    return dict(point,windows=[dict(receipt=r,current_t=clock(scores[r-1]),next_received=True,
         next_t=clock(scores[r] if outcomes[r]['legal'] else point['terminal']['time']),
         incoming=A.S.T.origin.arrival(point['events'],point['placements']['delivered'][r-1]),
         next_incoming=A.S.T.origin.arrival(point['events'],point['placements']['delivered'][r]))])

def run(core):
    A.seal();p=_read(A.HELD)
    selected=p['exact_new_following'][:1]+p['exact_lost_following'][:1]
    if not selected:return None
    A.S.C.worker([core]);proof=[]
    with closing(A.S.M.C.core.arena(detail='cad')) as cad,patch.object(A.S.M.C.core,'draw',A.S.C.plan.DRAW),A.S.C.NEAR.local.partner.enabled([]):
        reader=CourtClearance(cad.model,articulated=True)
        for case in selected:
            i=next(z['index']for z in p['rows'] if case in z['matched_later']);views=[]
            for role in ('stock','protected'):
                path=A.outfile('fresh',role,i);tape=_read(path)
                d=next(q for q in tape['points']if q['card']['id']==case['id'] and len(q['placements']['delivered'])>case['receipt']
                    and A.S.T.origin.arrival(q['events'],q['placements']['delivered'][case['receipt']-1])==case['initial_incoming'])
                if role=='stock':d=label_stock(d,case['receipt'])
                views.append(dict(role=role,source_sha256=_hash(path),**native.replay(d,case['receipt'],reader)))
            if views[0]['target_flight']!=views[1]['target_flight']:raise ValueError('Matched target changed in witness')
            proof.append(dict(held_case=case,proof=views))
            print('TT532 independent stock-reply proof',case['id'],case['receipt'],case['next'],flush=True)
    _write(OUT,dict(result_sha256=_hash(A.HELD),rows=proof,sealed_first_positive_negative_only=True))
    return proof

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--core',type=int,default=4);run(cli.parse_args().core)
