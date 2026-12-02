"""Compare first-cue observables without fitting an outcome cutoff."""
from pathlib import Path

import numpy as np

from . import tt328_continuous_feedback as base
from .tt4_transfer_trial import _hash,_read,_write


GEOMETRY=Path('artifacts/tt330_tracking_preparation/ordinary/feedback.json.gz')


def run():
    s=base.ROOT/'stock.json.gz'; a=base.finished('stock'); b=_read(GEOMETRY); rows=[]
    if a['cards']!=b['cards']:
        raise ValueError('Tracking and stock received different measured starts')
    for ra,rb in zip(a['rows'],b['rows'],strict=True):
        case=rb['shot']['id']; one=rb['tt328']['episodes'][0]; cue=one['cue']
        strong=lambda tape:next((n['tick'] for n in tape['searches'] if n.get('chosen') and n.get('robust')==2),None)
        own=lambda r:bool(r['placements']['delivered'] and r['placements']['delivered'][0]['near_landed'])
        src=dict(id=case,opening_paid=[own(r) for r in (ra,rb)],
                 retrospective_first_two_vote_stock_vs_tracking=[strong(r) for r in (ra,rb)],
                 whole_point_returns=[r['score']['learner'] for r in (ra,rb)],
                 actual_cue=cue,actual_geometry_changes=len(one['changed']))
        if cue and one['changed']:
            ep=one['changed'][0]
            if ep['tick']==cue['tick']:
                src.update(first_issued_minus_same_clock_incumbent=(np.asarray(ep['issued'])-ep['stock_u']).tolist(),
                     first_stock_intent=ep['stock_u'],time_to_stock_first_search_ticks=ra['searches'][0]['tick']-cue['tick'])
        rows.append(src)
    _write(base.ROOT/'geometry-cue-diagnostic.json',dict(stored_tape_hashes={str(x):_hash(x) for x in (s,GEOMETRY)},
       scope='All originally assigned cognate footage. No response threshold was trained or scored here. '
             'Stock search timings are retrospective contrasts, not observable before the early changed command.',rows=rows))


if __name__=='__main__':
    run()
