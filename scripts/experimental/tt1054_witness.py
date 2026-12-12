"""Independent event, command and optional CAD reissue for TT1054."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import tt1054_wrist_streaks as race, tt1053_wrist_verify as old
from .tt93_minimum_parity import NearestCourt
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

C, W = race.C, old.witness


def check(a, row, count, court, module):
    card = row['card']
    a.launch(row['shot'],card=card)
    a.partner.reset(seed=card['seed'])
    if court:
        W.guarded(a,court)
    tape = np.asarray(row['actions'])
    assert np.max(abs(tape))<=.8 and np.max(abs(tape[:,5]))<1.e-10
    contacts = []
    with W.contact_observer(a,contacts):
        for t,u in enumerate(tape):
            if module:
                assert not module.at(a.joints.copy())
            _,_,end,cap,_ = a.exchange(u,W.motor.MP.FAR_COMMAND)
            assert not cap and end==(t+1==len(tape))
    placements = a.point_placements()
    assert digest_json(a.events)==digest_json(row['events'])
    assert digest_json(placements)==row['placements']
    assert len(contacts)==sum(e['kind']=='contact' for e in a.events)
    assert all((v['side']==-1)==(v['player']==W.CARRIAGE) for v in contacts)
    for i,r in enumerate(placements['requested']):
        assert r['leg']==i and r['target']==list(C.source.E.W.A.DRAW(card,i))
    stats = W.native_stats(a.events)
    assert stats['near']==sum(bool(v['near_landed']) for v in placements['delivered'])
    item = dict(stats=stats, events=digest_json(a.events), placements=row['placements'],
                controls=len(tape), contacts=len(contacts), seconds=float(a.data.time))
    item['adjudication'] = W.validate_record(item,row,count)
    if court:
        W.verify_clearance(a)
        samples = a.clearance_result()
        terminal = W.mujoco.MjData(court.model)
        terminal.qpos[:] = a.data.qpos
        minimum = min((v[2] for v in court.distances(terminal,horizon=.025)), default=.025)
        item.update(samples=samples['samples']+1, minimum_m=min(minimum,samples['nearest']['signed_m']))
        assert not samples['penetration_samples'] and item['minimum_m']>0
        a._cad_reader = None
    return item


def run(role, indices, cad):
    deck = _read(race.PLAN)['deck']
    old_board = _read(C.board.MODEL)['winner']['spec']
    axes = np.array(old_board['axes'])@Rotation.from_rotvec(C.TURN,degrees=True).as_matrix()
    ready = _read(C.S.C.NEAR.source.PLAN)['ready']
    with (C.board.builder(dict(old_board,axes=axes.tolist())), C.S.C.speed.fast_court(),
          W.court(ready) as (a,model),patch.object(C.S.M.C.core,'draw',C.source.E.W.A.DRAW)):
        a.max_steps = 1000000
        a.model.camera(C.WRIST_CAMERA).fovy[0] = C.FOV
        court = NearestCourt(model.model) if cad else None
        module = old.local.BoxModule(a) if cad else None
        for i in indices:
            path = race.path(role,i)
            d = _read(path)
            assert d['protocol']==_hash(race.PLAN) and d['role']==role
            assert d['complete'] and race.match.verify_stream(d,deck,i)==d['returns']
            count, rows, start = 0, [], process_time()
            for row in d['points']:
                with C.S.C.NEAR.local.partner.enabled([]):
                    item = check(a,row,count,court,module)
                count = item['adjudication']['closing']
                rows.append(item)
                print(role,i,len(rows),count,round(process_time()-start,1),flush=True)
            assert rows[-1]['adjudication']['own_received_fault'] and count==d['returns']
            out = dict(protocol=d['protocol'],script=_hash(Path(__file__)),source=_hash(path),
                       returns=count,stretches=[r['stats']['near'] for r in rows],points=rows,
                       answered=sum(r['stats']['answered'] for r in rows),
                       controls=sum(r['controls'] for r in rows),cpu=process_time()-start)
            kind = 'cad' if cad else 'replay'
            if cad:
                out.update(minimum_m=min(r['minimum_m'] for r in rows),samples=sum(r['samples'] for r in rows))
            _write(race.ROOT/f'{kind}-{role}-{i:02}.json',out)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('role',choices=race.ROLES)
    parser.add_argument('indices',type=int,nargs='+')
    parser.add_argument('--cad',action='store_true')
    args = parser.parse_args()
    run(args.role,args.indices,args.cad)
