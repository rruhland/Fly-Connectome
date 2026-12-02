"""Independent whole-point reissue of the same sensed opening on both raw and new controls."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt391_residual_report as review, tt395_relative_policy as t
from .tt386_opening_receipts import opening
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.seal();rows={};id0=4966;law=t.LAW
    for role,path in (('raw',review.paths('held')['raw']),('relative',t.ROOT/'held-mixed.json.gz')):
        d=_read(path);card,r=next((c,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==id0)
        with (law.coach(law.draw,Counter()),law.h.old.base.native.driver.enabled(),
              law.low.base.native.centered(d['ready']),closing(law.OP.arena()) as a):
            a.launch(r['shot'],card=card);a.partner.reset(seed=card['seed']);trace=law.Trace(a)
            with patch.object(a,'_contacts',trace.capture):
                for u in r['actions']:a.exchange(u,np.zeros(5))
            pos=a.point_placements();stats=trace.result(pos,a.events);native=law.h.old.base.native.audit(a.events,opening_side=1)
            if digest_json([a.events,pos,stats,native])!=digest_json([r['events'],r['placements'],r['tt278'],r['score']]):
                raise ValueError('An archived controller failed exact complete native replay')
            rows[role]=dict(path=str(path),archive_sha256=_hash(path),action_sha256=digest_json(r['actions']),
                            native_sha256=digest_json(a.events),opening=opening(r),
                            score=[native['learner'],native['opponent']],duration_s=a.data.time)
    a,b=(v['opening'] for v in rows.values())
    if a['incoming_sha256']!=b['incoming_sha256'] or a['actual_paid'] or not b['powered_answer']:
        raise ValueError('No newly earned exact return followed by a real powered reply')
    center_change=None
    if a['touch_center'] is not None:
        center_change=float(np.linalg.norm(np.array(a['touch_center'])-np.array(b['touch_center'])))
    _write(t.ROOT/'4966-exact.json',dict(protocol_sha256=_hash(t.PLAN),policy_sha256=p['policy_sha256'],entries=rows,
               release=id0,opening_receipt=a['incoming_sha256'],touch_center_change_m=center_change))
    print('TT395 native witness',id0,rows,flush=True)


if __name__=='__main__':
    run()
