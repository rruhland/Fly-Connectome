"""Independently reissue the complete longest held search-free central point."""
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt258_receive_contract as witness, tt404_center_handoff as t
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import CourtClearance, contact_observer, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled


def revise():
    plan=t.seal();f=t.ROOT/'central-corrected.json.gz';doc=t.center.mixed.h.finished(f,t.N)
    if doc['cards']!=plan['decks']['central']['assessment']:raise ValueError('Not the same actual frozen central games')
    row=max(doc['rows'],key=lambda r:r['score']['learner']);card=row['placements']['card']
    if row['searches'] or row['tt386']['candidate_rollouts'] or row['tt386']['runtime_training_only_observer']:
        raise ValueError('Cannot claim pupil alone if training intervention is present')
    with (enabled(),t.center.speed.enabled(),t.MP.centered(doc['ready']),patch.object(t.center.core,'draw',t.center.central_draw),
          closing(t.center.core.arena()) as a,closing(t.center.core.arena(detail='cad')) as cad):
        checker=CourtClearance(cad.model,articulated=True);guarded(a,checker);contacts=[]
        with contact_observer(a,contacts):paths=witness.native_receives(a,card,row)
        verify_clearance(a);clearance=a.clearance_result()
        found=witness.classify(paths,row,witness.StockReach(a.model),a.partner.atlas.screen,receiving_goals=True)
        exact=digest_json(a.events)==digest_json(row['events']); score=t.MP.audit(a.events,opening_side=1)
        if (not exact or not digest_json(score)==digest_json(row['score']) or clearance['penetration_samples'] or
            a.launches!=1 or len(found)!=row['score']['opponent']):raise ValueError('Independent legal native play or complete CAD witness failed')
        if any(list(t.center.central_draw(card,x['leg']))!=x['target'] for x in row['placements']['requested']):
            raise ValueError('Rerun accidentaly changed independent far draw')
        x=[]; hit=[]
        for v in row['placements']['delivered']:
            if v['receive_line']:x.append(v['receive_line']['xyz'])
            if v['near_landed']:hit.append(v['near_contact']['ball'])
        ranges=lambda z:np.stack([np.min(z,axis=0),np.max(z,axis=0)]).tolist() if z else None
        out=dict(protocol=_hash(t.PLAN),source=str(f),sha256=_hash(f),release=card['id'],score=[score['learner'],score['opponent']],
                 steps=len(row['actions']),duration_s=a.data.time,received_xyz_range_at_y_minus_1_10=ranges(x),
                 paid_contact_xyz_range=ranges(hit),exact_native_event_digest=digest_json(a.events),safe_clearance=clearance,
                 actual_native_contacts=contacts,actual_incoming_support=found,one_launch=a.launches,
                 misses=t.physical.tally(row,'central')['counts'],independent_replay=True)
    _write(t.ROOT/'native-witness.json',out);print('TT404 physical proof',out['release'],out['score'],out['safe_clearance'],out['paid_contact_xyz_range'],flush=True)


if __name__=='__main__':revise()
