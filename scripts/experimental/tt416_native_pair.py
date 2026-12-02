"""Reissue a factual training triple from the same real archived input without the teacher."""
from collections import Counter
from contextlib import closing

import numpy as np

from . import tt416_intent_practice as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.seal();source=t.ROOT/'acquisition-0.json.gz';tape=_read(source);raw=_read(t.TEACHER_SOURCES[0]);L=t.L
    release=13039;entry=next(x for x in tape['batches'] if x['id']==release)['cases'][0];c0=entry['case']
    c,row=next((a,b) for a,b in zip(raw['cards'],raw['rows'],strict=True) if a['id']==release)
    prepared=[];n=c0['tick']
    with (L.coach(L.draw,Counter()),L.h.old.base.native.driver.enabled(),L.low.base.native.centered(raw['ready']),
          closing(L.OP.arena()) as a):
        for q in entry['branches']:
            a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed'])
            for j,u in enumerate(row['actions'][:n]):
                if j%2==0:t.batch.shared.prepare_rgb_state(a)
                a.exchange(u,np.zeros(5))
            if n%2==0:t.batch.shared.prepare_rgb_state(a)
            offset=len(a.events)
            for j,_,_,_,u in q['commands']:
                if j!=n and j%2==0:t.batch.shared.prepare_rgb_state(a)
                a.exchange(u,np.zeros(5))
            delivered={d['leg']:d for d in a.point_placements()['delivered']};one=delivered[c0['leg']]
            eh=digest_json(a.events[offset:]);hash_=L.h.arrival(a.events,one)
            if eh!=q['event_sha256'] or hash_!=q['native_exact_arrival'] or not one['near_landed'] or c0['leg']+1 not in delivered:
                raise ValueError('The supposed different actual choices do not independently reproduce')
            prepared.append(dict(intended=q['requested_planner_landing_x'],achieved=q['achieved_optical_departure'],
                                 native_receipt=hash_,native_suffix=eh,independent_legal_and_powered=True))
    _write(t.ROOT/'native-13039-alternatives.json',dict(protocol=_hash(t.PLAN),source=_hash(source),
            original_prefix_sha256=digest_json(row['actions'][:n]),source_release=release,leg=c0['leg'],branches=prepared))
    print('TT416 independently replayed three physically legal outgoing motions on one reached ball',flush=True)


if __name__=='__main__':run()
