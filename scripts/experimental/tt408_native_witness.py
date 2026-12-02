"""Reissue all original issued controls and powered replies on TT408's 22-return point."""
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt258_receive_contract as receipt, tt408_central_accrual as t
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import CourtClearance, contact_observer, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled


def report():
    p=t.seal();f=t.ROOT/'held-accrued.json.gz';d=t.center.mixed.h.finished(f,t.N_HELD)
    r=next(row for row in d['rows'] if row['shot']['id']==4930); c=r['placements']['card']; scope=t.center.core
    fit=_read(t.ROOT/(t.BLOCKS[-1]+'-credit.json'))
    z=r['tt386']
    if (r['score']['learner']!=22 or z['policy_sha256']!=fit['endpoint_sha256'] or z['runtime_training_only_observer'] or
        z['candidate_rollouts'] or r['searches'] or d['cards']!=p['decks']['held']['assessment']):raise ValueError('Not the designated frozen direct pupil’s physical rally')
    with (enabled(),t.center.speed.enabled(),t.MP.centered(d['ready']),patch.object(scope,'draw',t.center.central_draw),
          closing(scope.arena()) as a,closing(scope.arena(detail='cad')) as cad):
        guarded(a,CourtClearance(cad.model,articulated=True));contact=[]
        with contact_observer(a,contact):path=receipt.native_receives(a,c,r)
        verify_clearance(a);cad_stats=a.clearance_result();proof=receipt.classify(path,r,receipt.StockReach(a.model),a.partner.atlas.screen,receiving_goals=True)
        events_eq=digest_json(a.events)==digest_json(r['events']);placement_eq=digest_json(a.point_placements())==digest_json(r['placements'])
        if (not events_eq or not placement_eq or a.launches!=1 or cad_stats['penetration_samples'] or
            digest_json(t.MP.audit(a.events,opening_side=1))!=digest_json(r['score'])):
            raise ValueError('Independent vehicle, referee or complete clearance verification failed')
        if any(q['target']!=list(t.center.central_draw(c,q['leg'])) for q in r['placements']['requested']):raise ValueError('Wrong independent requested flight')
        out=dict(protocol_sha256=_hash(t.PLAN),source_sha256=_hash(f),model_sha256=z['policy_sha256'],id=c['id'],
                 actual_score=[r['score']['learner'],r['score']['opponent']],unchanged_commands=len(r['actions']),
                 total_native_seconds=float(a.data.time),exact_placed_native_events_sha256=digest_json(a.events),
                 all_native_placements_exact=placement_eq,safe_CAD=cad_stats,original_near_far_contacts=contact,
                 independently_attained_offers=proof,point_end=a.events[-1],one_launch=a.launches)
    _write(t.ROOT/'native-witness-4930.json',out);print('TT408 verified',out['actual_score'],out['total_native_seconds'],out['safe_CAD'],flush=True)


if __name__=='__main__':report()
