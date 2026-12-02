"""Reproduce the acquired direct return and the earlier failed stroke on the same received ball."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt391_residual_report as review, tt391_residual_direct as t
from .tt386_opening_receipts import opening
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.seal();roles={};id0=7375;subject=t.law
    for k in ('raw','residual'):
        path=review.paths('held')[k];d=_read(path)
        c,r=next((a,b) for a,b in zip(d['cards'],d['rows'],strict=True) if a['id']==id0)
        with (subject.coach(subject.draw,Counter()),subject.h.old.base.native.driver.enabled(),
              subject.low.base.native.centered(d['ready']),closing(subject.OP.arena()) as a):
            a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);trace=subject.Trace(a)
            with patch.object(a,'_contacts',trace.capture):
                for u in r['actions']:a.exchange(u,np.zeros(5))
            pos=a.point_placements();stats=trace.result(pos,a.events);native=subject.h.old.base.native.audit(a.events,opening_side=1)
            if digest_json([a.events,pos,stats,native])!=digest_json([r['events'],r['placements'],r['tt278'],r['score']]):
                raise ValueError('Original commands did not reproduce actual learned whole game')
            roles[k]=dict(tape=str(path),source_sha256=_hash(path),command_sha256=digest_json(r['actions']),
                          native_event_sha256=digest_json(a.events),actual_opening=opening(r),
                          official_score=[native['learner'],native['opponent']],duration_s=a.data.time)
    a,b=(r['actual_opening'] for r in roles.values())
    if a['incoming_sha256']!=b['incoming_sha256'] or a['actual_paid'] or not b['powered_answer']:
        raise ValueError('This is not a new rewarded skilled return on a shared physical opening')
    _write(t.ROOT/'fresh-7375-exact.json',dict(protocol=_hash(t.PLAN),release=id0,roles=roles,
                  start_receipt=a['incoming_sha256'],actual_paddle_ball_center_change_m=float(np.linalg.norm(
                    np.asarray(a['touch_center'])-np.asarray(b['touch_center']))),
                  readout=p['policy_sha256'],note='Observed scoring and powered far follow-up, not imparted by replay'))
    print('TT391 action-only exact paid witness',id0,b['departure'],roles['residual']['official_score'],flush=True)


if __name__=='__main__':run()
