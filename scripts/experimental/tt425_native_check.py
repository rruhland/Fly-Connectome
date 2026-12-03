"""Reissue the two motor tapes for the held opening changed from fault to a powered return."""
from contextlib import closing
from unittest.mock import patch

from . import tt258_receive_contract as receipt, tt425_carried_history as study
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import CourtClearance, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled


def check():
    comparisons={}
    center=study.assay.center
    for role in ('entry','trained'):
        path=study.ROOT/f'assessment-{role}.json.gz'
        tape=_read(path)
        c,r=next((c,r) for c,r in zip(tape['cards'],tape['rows'],strict=True) if c['id']==4434)
        with (enabled(),center.speed.enabled(),center.MP.centered(tape['ready']),
              patch.object(center.core,'draw',study.assay.wider.wider.STOCK_DRAW),
              closing(center.core.arena()) as a,closing(center.core.arena(detail='cad')) as cad):
            guarded(a,CourtClearance(cad.model,articulated=True))
            receipt.native_receives(a,c,r)
            verify_clearance(a)
            if any(digest_json(x)!=digest_json(y) for x,y in [(a.events,r['events']), (a.point_placements(),r['placements']),
                   (center.MP.audit(a.events,opening_side=1),r['score'])]) or a.launches!=1:
                raise ValueError('Physical reissue changed the point')
            offers=a.point_placements()['delivered']
            o=offers[0]
            release=next(e for e in a.events if e['kind']=='separation' and e.get('collider')=='learner_racket' and e['time']>=o['near_contact']['time'])
            comparisons[role]=dict(incoming=study.assay.wider.recovery.arrival(a.events,o),paid=bool(o['near_landed']),
                                   answered=len(offers)>1,velocity=release['velocity'],contact_xyz=o['near_contact']['ball'],
                                   all_events=digest_json(a.events),native_score=[r['score']['learner'],r['score']['opponent']],
                                   clearance=a.clearance_result(),tape=_hash(path))
    a,b=comparisons.values()
    if a['incoming']!=b['incoming'] or a['paid'] or not (b['paid'] and b['answered']):
        raise ValueError('Opening did not match the measured rescue')
    _write(study.ROOT/'opening-4434.json',comparisons)
    print([(k,v['velocity'],v['native_score']) for k,v in comparisons.items()])


if __name__=='__main__':
    check()
