"""Native action-only audit of one optically large response and later-point divergence."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt402_exit_learning as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def run():
    study.seal(); law=study.LAW; out={}
    for launch in (8363,3573):
        out[str(launch)]={}
        for mode in ('zero','plus','minus'):
            src=study.ROOT/f'practice-{mode}.json.gz';d=_read(src)
            i=next(i for i,c in enumerate(d['cards']) if c['id']==launch)
            c,r=d['cards'][i],d['rows'][i]
            with (law.coach(law.draw,Counter()),law.h.old.base.native.driver.enabled(),
                  law.low.base.native.centered(d['ready']),closing(law.OP.arena()) as a):
                a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);trace=law.Trace(a)
                with patch.object(a,'_contacts',trace.capture):
                    for u in r['actions']:a.exchange(u,np.zeros(5))
                pos=a.point_placements();stats=trace.result(pos,a.events);native=law.h.old.base.native.audit(a.events,opening_side=1)
                if digest_json([a.events,pos,stats,native])!=digest_json([r['events'],r['placements'],r['tt278'],r['score']]):
                    raise ValueError('Physical exact command-only reissue failed')
                m=pos['delivered'][0];hit=m['near_contact']
                end=next((e for e in a.events if e['kind']=='separation' and e.get('collider')=='learner_racket'
                          and hit is not None and e['time']>=hit['time']),None)
                out[str(launch)][mode]=dict(
                    source=str(src),source_sha256=_hash(src),tape_sha256=digest_json(r['actions']),receipts=pos['delivered'],
                    events_sha256=digest_json(a.events),opening_incoming_sha256=law.h.arrival(a.events,m),
                    touch=hit is not None,hit_center=None if hit is None else hit['ball'],paid=m['near_landed'],
                    separate_velocity=None if end is None else end['velocity'],native_terminal=a.events[-1],
                    score=[native['learner'],native['opponent']],native_seconds=a.data.time)
        if len({c['opening_incoming_sha256'] for c in out[str(launch)].values()})!=1:
            raise ValueError('This is not a causal identical-opening diagnostic')
    _write(study.ROOT/'exact-audit.json',dict(protocol_sha256=_hash(study.PLAN),roles=out))
    for q,r in out.items():
        print(q,[(k,v['score'],v['separate_velocity'],v['native_terminal']['kind']) for k,v in r.items()],flush=True)


if __name__=='__main__':run()
