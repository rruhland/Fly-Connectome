"""Independent complete reissue of 6565, including the valid powered reply."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt420_autonomous_rate as t
from .tt386_opening_receipts import opening
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def run(alternate=False):
    r=t.L;out={};scope=t.ROOT;trial=('base','autonomous');protocol=t.PLAN;release=6565
    if alternate:
        from . import tt420_supported_goal as support
        scope=support.ROOT; protocol=support.PLAN;trial=support.MODES;release=7141
    t.seal()
    for role in trial:
        f=scope/f'{role}.json.gz';d=_read(f)
        ca,ro=next((c,a) for c,a in zip(d['cards'],d['rows'],strict=True) if c['id']==release)
        with (r.coach(r.draw,Counter()),r.h.old.base.native.driver.enabled(),r.low.base.native.centered(d['ready']),
              closing(r.OP.arena()) as a):
            a.launch(ro['shot'],card=ca);a.partner.reset(seed=ca['seed']);trace=r.Trace(a)
            with patch.object(a,'_contacts',trace.capture):
                for u in ro['actions']:a.exchange(u,np.zeros(5))
            n=r.h.old.base.native.audit(a.events,opening_side=1)
            pos=a.point_placements();dcs=trace.result(pos,a.events)
            if digest_json([a.events,pos,dcs,n])!=digest_json([ro['events'],ro['placements'],ro['tt278'],ro['score']]):
                raise ValueError('Original actions did not exactly reproduce all actual events')
            out[role]=dict(tape=str(f),sha256=_hash(f),command_hash=digest_json(ro['actions']),
                           native_event_hash=digest_json(a.events),opening=opening(ro),
                           complete_native_points=[n['learner'],n['opponent']],elapsed_s=a.data.time,
                           chosen_public_goals=ro['tt420']['public_goal_choice'])
    x=out['base']['opening'];y=out[trial[-1]]['opening']
    if x['incoming_sha256']!=y['incoming_sha256'] or x['actual_paid'] or not y['powered_answer']:
        raise ValueError('Not a newly earned actual identical opening')
    center_distance=None if x['touch_center'] is None else float(np.linalg.norm(np.array(x['touch_center'])-y['touch_center']))
    _write(scope/f'exact-{release}.json',dict(protocol=_hash(protocol),release=release,verified=out,
           native_ball_contact_center_distance_m=center_distance))
    print('TT420 exact actual learned opening',release,out,flush=True)


if __name__=='__main__':
    import sys
    run(alternate='--alternate' in sys.argv)
