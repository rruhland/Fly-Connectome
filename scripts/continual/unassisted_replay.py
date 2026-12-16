"""CL312. Reissue the full policy, then independently rerun native command histories."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import unassisted as game
from .unassisted import ROOT,digest,_read,_write


def reissue(arm,data,deck,ready):
    agent = game.Rally(arm,data['online'])
    extra = iter(deck['continuation_ids'])
    limits = agent.player.bank.limits
    stride,lo,hi = limits[:,:5]
    for i,(g,card) in enumerate(zip(data['games'],deck['assessment'],strict=True)):
        agent.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            if k:
                card = dict(card,id=next(extra))
            assert p['card']==card and p['shot']==deck['shots'][str(card['id'])]
            agent.point()
            ref = np.asarray(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(ref,r)
                rate = agent.step(receipt,x,np.array(q),ref)
                np.testing.assert_array_equal(u,np.r_[rate,0.])
                ref = np.clip(ref+stride*rate,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.memory.n


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    path = ROOT/f'live-{slot}.json.gz'
    files = {Path(__file__),path,Path(w.G.S.C.speed.__file__)}
    data = _read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    reissue(body.Arm(),data,_read(game.source(slot%2))['deck'],ready)
    stand = game.cap.opening.live.base.stand
    proofs = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for g in data['games']:
            opening = 0
            rows = []
            for p in g['points']:
                step = a.exchange
                inputs = iter(p['obs'])
                def execute(*args,**kwargs):
                    q = next(inputs)[2]
                    np.testing.assert_array_equal(a.joints[:5],q)
                    return step(*args,**kwargs)
                with patch.object(a,'exchange',execute):
                    proof = w.replay(a,p,opening)
                assert next(inputs,None) is None
                opening = proof['count']['closing']
                rows.append(proof)
            assert g['returns']==opening and g['complete']==rows[-1]['count']['own_received_fault']
            proofs.append(rows)
    _write(ROOT/f'replay-{slot}.json',dict(proofs=proofs,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
