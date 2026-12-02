"""Independently reissue the actual early-only earned physical practice witness."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt410_early_whole_motion as t
from .tt386_opening_receipts import opening
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def run(deployed=False):
    l=t.L;p=t.seal();out={};name=11753 if deployed else 13977
    variants=('taught','base') if deployed else ('early','late')
    for mode in variants:
        path=t.ROOT/(f'wide-{mode}.json.gz' if deployed else f'{mode}-teach.json.gz');d=_read(path)
        c,r=next((x,y) for x,y in zip(d['cards'],d['rows'],strict=True) if x['id']==name)
        with (l.coach(l.draw,Counter()),l.h.old.base.native.driver.enabled(),
              l.low.base.native.centered(d['ready']),closing(l.OP.arena()) as a):
            a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);trace=l.Trace(a)
            with patch.object(a,'_contacts',trace.capture):
                for u in r['actions']:a.exchange(u,np.zeros(5))
            pos=a.point_placements();paths=trace.result(pos,a.events);result=l.h.old.base.native.audit(a.events,opening_side=1)
            if digest_json([a.events,pos,paths,result])!=digest_json([r['events'],r['placements'],r['tt278'],r['score']]):
                raise ValueError('Not an exact independent action-only full point')
        out[mode]=dict(path=str(path),file_sha256=_hash(path),commands_sha256=digest_json(r['actions']),
                       actual_native_events_sha256=digest_json(r['events']),opening=opening(r),
                       score=[result['learner'],result['opponent']],whole_point_s=r['tt243']['native_game_s'])
    a,b=(out[k]['opening'] for k in variants)
    if a['incoming_sha256']!=b['incoming_sha256'] or not a['powered_answer'] or b['actual_paid']:
        raise ValueError('Expected real unique powered paid return on exactly same measured receipt')
    _write(t.ROOT/(f'wide-{name}-exact.json' if deployed else f'early-{name}-exact.json'),
           dict(protocol_sha256=_hash(t.PLAN),physical_roles=out,release=name))
    print('TT410 early exact',name,out,flush=True)


if __name__=='__main__':
    import sys
    run(deployed='--deployed' in sys.argv)
