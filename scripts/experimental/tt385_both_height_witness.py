"""Independently reproduce a complete mixed point with paid upper and lower contacts."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt385_varied_checkpoint as experiment
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_write


def run():
    t=experiment.match; src=experiment.tape('mixed');doc=t.h.finished(src,t.N)
    index=next(j for j,c in enumerate(doc['cards']) if c['id']==4361)
    c=doc['cards'][index];r=doc['rows'][index];modes={v['leg']:v['mode'] for v in r['tt381']['invitations']}
    with (t.coach(t.draw,Counter()),t.h.old.base.native.driver.enabled(),t.low.base.native.centered(doc['ready']),
          closing(t.OP.arena()) as a):
        a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);trace=t.Trace(a)
        with patch.object(a,'_contacts',trace.capture):
            for u in r['actions']:a.exchange(u,np.zeros(5))
        pos=a.point_placements(); case=trace.result(pos,a.events);g=t.h.old.base.native.audit(a.events,opening_side=1)
        if digest_json([a.events,pos,case,g])!=digest_json([r['events'],r['placements'],r['tt278'],r['score']]):
            raise ValueError('Full signed action replay failed to reproduce native evidence and score')
        present={v['leg'] for v in pos['delivered']}; earned=[]
        for source,issued in zip(case,pos['delivered'],strict=True):
            observed=source['tt381']; leg=issued['leg']
            if observed['actual_deep_lower_contact'] or observed['actual_upper_contact']:
                earned.append(dict(leg=leg,invitation=modes[leg],contact=observed['native_center_at_contact'],
                                  actual_lower=observed['actual_deep_lower_contact'],actual_upper=observed['actual_upper_contact'],
                                  paid=issued['near_landed'],powered=issued['near_landed'] and leg+1 in present,
                                  actual_arrival=observed['actual_arrival_sha256'],independent_timed_upper=observed['upper_timed']))
        arms={('lower' if q['actual_lower'] else 'upper') for q in earned if q['paid'] and q['powered']}
        if arms!={'lower','upper'}:raise ValueError('The same complete point did not actually earn both heights')
        receipt=dict(trial_protocol=_hash(experiment.PLAN),archived_tape=str(src),archive_sha256=_hash(src),release=c['id'],
                     played_seconds=a.data.time,actual_counted=[g['learner'],g['opponent']],commands=len(r['actions']),
                     all_native_events_sha256=digest_json(a.events),all_actual_observations_sha256=digest_json(case),
                     height_hits=earned,point_end=next(e for e in reversed(a.events) if e['kind']=='point'))
    _write(experiment.ROOT/'4361-both-heights-native.json',receipt)
    print('TT385 exact both heights witness',receipt['release'],receipt['actual_counted'],len(earned),flush=True)


if __name__=='__main__':run()
