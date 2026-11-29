"""Reissue TT191's exact native roots and continued stroke with stock force/CAD checks."""
from pathlib import Path

import numpy as np

from . import tt191_stock_branches as atlas
from . import tt191_patch_continuation as transport
from .tt186_motor_audit import audit
from .tt4_transfer_trial import _hash,_read,_write


def run():
    d=_read(transport.OUT); s=_read(atlas.OUT)
    if not d['complete'] or d['protocol']!=_hash(transport.PLAN) or s['protocol']!=_hash(atlas.PLAN):
        raise ValueError('Incomplete exact stage receipts')
    old=_read(transport.SOURCE);i=transport.SOURCE_ROW;c=old['cards'][i];source=old['rows'][i]
    h=transport.hard; rows=[]
    with h.t72.lateral.fixture.school.enabled(cameras=False),h.MP.centered(old['ready']):
        a=h.MP.arena(width=64,height=48);cad=h.MP.arena(width=64,height=48,detail='cad');clear=h.QUAL.GripClearance(cad.model,stock=True)
        try:
            for branch in d['branches']:
                replay=[('root',branch['root'])]+[(f'step-{r["stage"]}',r['native']) for r in branch['steps'] if r['native']]
                for tag,x in replay:
                    note=audit(a,clear,c,source,dict(role='stock tangential continuation'),x,transport.HOME_FROM)
                    hit=x['contact'];f=next((z for z in x['events'] if z['kind']=='legal_return' and z['side']==1
                                            and z['time']>hit['time_s']),None)
                    diff=next((k for k,(u,v) in enumerate(zip(branch['root']['commands'],x['commands'])) if u!=v),None)
                    rows.append(dict(arm=branch['arm'],tape=tag,first_different_control=diff,
                                      departing_velocity_mps=x['depart'],far_landing_xyz=None if f is None else f['ball'],**note))
        finally:a.close();cad.close()
    print('TT191 verified',[(r['arm'],r['tape'],r['observed_contact']['radial_m'],r['landed'],r['answered'],r['sampled']) for r in rows],flush=True)
    _write(transport.ROOT/'independent-native.json',dict(geometry=_hash(atlas.OUT),transport=_hash(transport.OUT),rows=rows,
        original_stock=True,scope='Practice only on matched natural original delivery. No score promotion from radii outside 58 mm.'))


if __name__=='__main__':run()
