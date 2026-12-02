"""Independent fixed-stock CAD/receiving witness for the official long TT257 point."""

from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time
import gzip
import json

import numpy as np

from . import tt257_bound_games as game
from . import tt256_reachable_opponent as opponent
from . import tt258_receive_contract as contract
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_partner import CARRIAGE
from .tt37_opponent_audit import CourtClearance,contact_observer,guarded,verify_clearance
from .tt54_training_speedups import enabled


def witness(path,index,output):
    start=monotonic(); cpu=process_time()
    raw=path.read_bytes()
    doc=json.loads(gzip.decompress(raw)); assigned=_read(game.PLAN)['assessment']
    if doc['cards']!=assigned or index>=len(doc['rows']):
        raise ValueError('Need the actual assigned complete frozen evaluation point')
    card=assigned[index]; row=doc['rows'][index]
    version=dict(profile=opponent.PROFILE,implementation=_hash(Path(opponent.__file__)),atlas=_hash(opponent.ATLAS))
    if row['reach_version']!=version or row['memory']['before']!=row['memory']['after'] or row['score']['learner']<100:
        raise ValueError('Wrong physical source or not a frozen 100-return witness')
    if row['events'][-1]['kind']!='point':
        raise ValueError('Witness needs full, naturally completed point')
    snapshot=output.with_name(output.stem+'-tape.json.gz')
    _write(snapshot,dict(cards=[card],rows=[row],ready=doc['ready'],cap=doc['cap'],
                         authoritative_source=str(path),source_snapshot_sha256=sha256(raw).hexdigest(),ordinal=index+1))
    with enabled(),contract.bench.centered(doc['ready']),closing(opponent.arena()) as a,closing(opponent.arena(detail='cad')) as cad:
        full_cad=CourtClearance(cad.model,articulated=True)
        guarded(a,full_cad)
        contacts=[]
        with contact_observer(a,contacts):
            paths=contract.native_receives(a,card,row)
        verify_clearance(a)
        safety=a.clearance_result()
        if a.launches!=1 or safety['penetration_samples'] or len(contacts)!=sum(e['kind']=='contact' for e in row['events']):
            raise ValueError('Single-launch, physical contacts or full-CAD witness failed')
        if any((p['side']==-1)!=(p['player']==CARRIAGE) for p in contacts):
            raise ValueError('Unexpected physical body produced the racket contact')
        times=[p['time_s'] for p in contacts]
        if np.any(np.diff(times)<=0) or any(a0['side']==b0['side'] for a0,b0 in zip(contacts,contacts[1:])):
            raise ValueError('Archived racket events do not alternate uninterrupted')
        stats=contract.StockReach(a.model)
        offers=contract.classify(paths,row,stats,a.partner.atlas.screen,receiving_goals=True)
        attempts=contract.attempts(row)
        if any(list(opponent.draw(card,r['leg']))!=r['target'] for r in attempts):
            raise ValueError('Native opponent selected a changed or unassigned draw')
        measure=contract.quality_table(offers)
        paid=[v for v in row['score']['shots'] if v['side']==1]
        if sum(v['paid'] for v in offers)!=len(paid) or len(offers)!=row['score']['opponent']:
            raise ValueError('Every near/far credited reward must match a physical offer')
        one=dict(ordinal=index+1,card=card,profile=version,source=str(path),source_snapshot_sha256=sha256(raw).hexdigest(),
                 source_plan_sha256=_hash(game.PLAN),tape=str(snapshot),tape_sha256=_hash(snapshot),
                 referee_event_sha256=digest_json(a.events),one_launch=a.launches,simulation_s=float(a.data.time),
                 controls=len(row['actions']),first_100_arm_landing_s=paid[99]['landing'],score=row['score'],
                 ended=row['events'][-1],full_cad=safety,actual_contacts=contacts,statistics=measure,
                 receiving_offers=offers,requests=attempts,clock=safety['samples'],wall_s=monotonic()-start,
                 cpu_s=process_time()-cpu)
        _write(output,one)
        print('Verified',card['id'],row['score']['learner'],row['score']['opponent'],safety,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('index',type=int,help='Zero-based official preassigned row')
    p.add_argument('output',type=Path)
    a=p.parse_args()
    witness(a.source,a.index,a.output)
