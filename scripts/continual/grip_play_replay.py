"""CL895. Reissue from observations uninterrupted, then replay in a separate court."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import grip_play as job
from .grip_play import ROOT, audit, live, game


def reissue(agent, deck, ready, blocks, feed):
    stride, lo, hi = agent.player.bank.limits[:, :5]
    for b, block in enumerate(blocks):
        assert block['table'] == agent.table and len(block['games']) == 6
        assert block["feeds_sha256"] == audit.digest(feed.motor.G.FEEDS)
        for i, g in enumerate(block['games'], 6*b):
            agent.begin((-1, 1)[i%2])
            for k, point in enumerate(g['points']):
                assert feed.required_serve(deck, i, k) == (point['card'], point['shot'])
                agent.point()
                ref = np.array(ready[:5])
                paid = {e['step'] for e in point['events'] if e['kind']=='legal_return' and e['side']==1}
                for j, ((receipt, x, q, r), u) in enumerate(zip(point['obs'], point['actions'], strict=True)):
                    assert receipt == (j in paid)
                    np.testing.assert_array_equal(ref, r)
                    cmd = agent.step(receipt, x, np.array(q), ref)
                    np.testing.assert_array_equal(u, np.r_[cmd, 0.])
                    ref = np.clip(ref+stride*cmd, lo, hi)
                agent.finish()
            assert g['requests'] == agent.requests
        p = agent.player
        assert block['state'] == dict(gain=vars(p.gain), n=p.memory.n, action=p.action)


def repeat(w, a, g):
    opening = 0
    proofs = []
    for point in g['points']:
        step = a.exchange
        inputs = iter(point['obs'])
        def execute(*args, **kwargs):
            np.testing.assert_array_equal(a.joints[:5], next(inputs)[2])
            return step(*args, **kwargs)
        with patch.object(a, 'exchange', execute):
            proof = w.replay(a, point, opening)
        assert next(inputs, None) is None
        opening = proof['count']['closing']
        proofs.append(proof)
    assert g['returns'] == opening and proofs[-1]['count']['own_received_fault']
    return proofs


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1065_rotary_transfer as body, tt19_so101 as robot
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    files = {Path(__file__), Path(job.__file__), Path(w.G.S.C.speed.__file__)}
    panel, role = job.paired_rosters.PANELS[slot//2]
    deck = audit.load(panel.ALLOCATION, files)['deck']
    ready = job.job.worker._read(w.G.S.C.NEAR.source.PLAN)['ready']
    blocks = [audit.load(ROOT/f'play-{slot}-{i}.json.gz', files) for i in range(4)]
    if not slot%2:
        prior = audit.load(panel.ROOT/role/'live-0.json.gz', files)['games']
        for old, new in zip(prior[:6], blocks[0]['games'], strict=True):
            assert old['returns'] == new['returns']
            for p, q in zip(old['points'], new['points'], strict=True):
                assert all(p[k] == q[k] for k in ('actions', 'obs', 'events'))
    arm, shift = body.Arm(), job.engine.load_shift()
    table, _ = job.practice(arm, shift, files)
    agent = job.Agent(live.base.fit.load(files), arm, shift, table, slot%2 == 1)
    reissue(agent, deck, ready, blocks, w.W)
    stand = game.cap.opening.live.base.stand
    proofs = []
    with stand.arena_context(), w.G.S.C.speed.fast_court():
        for block in blocks:
            angle = block['angle']
            with (patch.object(robot, '_BLADE_TWIST', robot._BLADE_TWIST+angle),
                  w.W.court(ready) as (a, _), patch.object(w.N, 'S', far), w.N.course(a),
                  w.G.S.C.NEAR.local.partner.enabled([])):
                job.blade_rotation.check_model(a.model, angle)
                a.max_steps = 1000000
                for g in block['games']:
                    proofs.append(repeat(w, a, g))
            print(slot, len(proofs), flush=True)
    job.job.worker._write(ROOT/f'replay-{slot}.json', dict(proofs=proofs, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
