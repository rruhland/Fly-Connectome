"""CL1645. Play the shared pan change in the native arm from launch."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import award_pan as pan, late_meeting_capture as old
from .award_pan import ROOT
from .late_meeting_capture import cpu, digest, pins, history, SOURCE, PANELS

ARCHIVE = old.ROOT/'trials.json.gz'
BASE = old.ROOT/'cuts.npz'


def archives():
    assert digest(ROOT/'PROTOCOL.md')==pan.LOCK
    assert digest(SOURCE)=='3323509b96cd32a0e6c7bed40702c326b85bbc667499cd1d30c50a5002b4f855'
    assert digest(ARCHIVE)=='c5f67888cacc316a29aad43dc878dd0caf06b9a9f1661058ce728e7a42a1321f'
    return history.load(SOURCE)['rows'],history.load(ARCHIVE)


def capture(arena,w,long,shot,row,motor,offset):
    start,end = pan.window(row)
    card = row['card']
    arena.launch(shot,card=card)
    arena.partner.reset(seed=card['seed'])
    tape = np.array(row['actions'][:end])
    tape[start:start+pan.WIDTH,:5] = pan.pulse(offset,motor.limits)
    step,lo,hi = motor.limits[:,:5]
    initial = np.array(row['obs'][start][3])
    path = initial+np.cumsum(tape[start:,:5]*step,axis=0)
    assert np.all((lo-1e-10<=path)&(path<=hi+1e-10))
    qlog = []
    for j,u in enumerate(tape):
        last = arena.joints.copy()
        if j<=start or not offset:
            assert last[:5].tolist()==row['obs'][j][2]
        if j>=start:
            qlog.append(last[:5])
        assert max(abs(u))<=.8 and not u[5]
        _,_,done,limit,_ = arena.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not (done or limit)
    past = [e for e in row['events'] if e['step']<=end]
    # No earlier ball or placement change is admissible on either reply.
    assert w.digest_json(arena.events)==w.digest_json(past)
    ref = arena.data.ctrl[arena._arm_ids[1][2]].copy()
    q = arena.joints.copy()
    np.testing.assert_allclose(ref[:5],path[-1],rtol=0,atol=1e-10)
    args = (np.zeros_like(motor.actor.gain),q,last,ref,motor.limits[0])
    cut = long.P.cache._Cut.capture(arena,args)
    assert not cut.received and not long.P.V.table_contact(past,end)
    return dict(state=cut.state,q=q,prev=last,ref=ref,tick=end,start=start,
                id=card['id'],shift=row['shift'],offset=offset,events=w.digest_json(past),
                before=np.pad(qlog,((0,60-len(qlog)),(0,0))))


def main():
    out = ROOT/'cuts.npz'
    assert not out.exists()
    rows,source = archives()
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as rival
    from scripts.experimental import tt1432_long_cut as long
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as capture_module

    stock = capture_module.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),plan,SOURCE,ARCHIVE,BASE,ROOT/'PROTOCOL.md',*PANELS.values()}
    files.update(Path(m.__file__) for m in (w,w.W,w.N,rival,w.G.S.C.speed,stand,stock,
                 capture_module,history,long,long.P.cache,long.P.V,pan,pan.meeting,pan.meeting.motor,old))
    games = {key:_read(path)['games'] for key,path in PANELS.items()}
    cuts = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',rival),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([]),np.load(BASE) as base):
        stock.geometry(a.model,'stock')
        a.max_steps = 1000000
        motor = long.P.T.motor('prior')
        np.testing.assert_array_equal(motor.limits[:,:5],source['limits'])
        for i,row in enumerate(rows):
            point, = games[row['panel']][row['i']]['points']
            for offset in pan.OFFSETS:
                d = capture(a,w,long,point['shot'],row,motor,offset)
                if not offset:
                    for k in base.files:
                        np.testing.assert_array_equal(d[k],base[k][i])
                cuts.append(d)
                print(i,d['id'],offset,round(cpu(),2),flush=True)
    with out.open('xb') as stream:
        np.savez_compressed(stream,**{k:np.stack([c[k] for c in cuts]) for k in cuts[0]})
    with (ROOT/'capture.json').open('x') as stream:
        json.dump(dict(pins=pins(files|{out}),cpu=cpu()),stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
