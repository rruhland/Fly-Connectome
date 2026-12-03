"""Verify the single pupil-completed positive without re-running the teacher."""
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt424_support_dropout as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.seal();tape=_read(t.PRACTICE);r=next(b for b in tape['cases'] if b['case']['id']==9685)
    src=t.SOURCES[r['case']['source']];d=_read(src)
    c,row=d['cards'][r['case']['index']],d['rows'][r['case']['index']];b=r['case'];f=r['intervention'];start=b['tick'];L=t.L
    result={}
    with (L.coach(L.draw,Counter()),L.h.old.base.native.driver.enabled(),L.low.base.native.centered(d['ready']),closing(L.OP.arena()) as a):
        for role in ('unchanged','withdrawn-teacher'):
            a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed']);before=[]
            for i,u in enumerate(row['actions'][:start]):
                if i%2==0:t.old.batch.shared.prepare_rgb_state(a)
                a.exchange(u,np.zeros(5));before.append(u)
            if start%2==0:t.old.batch.shared.prepare_rgb_state(a)
            cut=len(a.events);prior=digest_json(a.events);actual=[]
            controls=(row['actions'][start:] if role=='unchanged' else [x['actual_signed'] for x in f['actual_commands']])
            for i,u in enumerate(controls,start):
                if i!=start and i%2==0:t.old.batch.shared.prepare_rgb_state(a)
                a.exchange(u,np.zeros(5));actual.append(u)
            events=(digest_json(a.events) if role=='unchanged' else digest_json(a.events[cut:]))
            know=digest_json(row['events']) if role=='unchanged' else f['event_sha256']
            if events!=know:raise ValueError('Independent rendered-free reissue changed recorded physical event ledger')
            ds={x['leg']:x for x in a.point_placements()['delivered']};y=ds[b['leg']]
            result[role]=dict(actual_native_arrival=L.h.arrival(a.events,y),contact=y['near_contact'],
                              legal=bool(y['near_landed']),powered=b['leg']+1 in ds,
                              whole_verified_end_s=float(a.data.time),command_sha256=digest_json(before+actual),
                              all_native_events_sha256=digest_json(a.events),prefix_sha256=prior)
    a,b=(result[k] for k in ('unchanged','withdrawn-teacher'))
    if (a['actual_native_arrival']!=b['actual_native_arrival'] or a['prefix_sha256']!=b['prefix_sha256']
            or a['legal'] or not b['legal'] or not b['powered'] or b['contact']['time']<=(start+t.FIRST_TICKS)*t.MP.DT):
        raise ValueError('Independent physical exact after-withdrawal rescue certification failed')
    _write(t.ROOT/'native-9685-exact.json',dict(protocol_sha256=_hash(t.PLAN),actual_training_sha256=_hash(t.PRACTICE),
           unchanged_source_sha256=_hash(src),release=c['id'],leg=r['case']['leg'],certified=result))
    print('TT424 exact preserved witness 9685',result['unchanged']['contact'],result['withdrawn-teacher']['contact']['time'],flush=True)


if __name__=='__main__':run()
