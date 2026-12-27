"""CL1912. Re-observe each reply and decide through a direct public callback."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import forked_intercept_memory as memory, forked_intercept_native as test
from .forked_intercept_native import ROOT, native, capture, read, digest, cpu, study, pins

PLAN = ROOT/'RECALL.md'
LOCK = '94adc43dbd51b6ee641a3d25beb79a9e828f016384b4a1f63d85580eeefc7119'
OUT = ROOT/'responsive.json.gz'


def practice(files):
    assert digest(PLAN) == LOCK
    files.update((PLAN, Path(__file__), Path(memory.__file__), test.OUT, capture.exchange.OUT))
    prior = read(test.OUT)
    assert all(digest(k) == h for k, h in prior['pins'].items())
    items = list(test.cases(files))
    return prior, items


def lessons(prior, items, omit=None):
    bank = memory.Bank()
    for row, (case, pair, _) in zip(prior['rows'], items, strict=True):
        if row['i'] != omit:
            bank.learn(pair[0]['seen'], row['first']['rates'], row['options'][0]['rates'])
            assert bank.records[-1][1] == row['positive']
    return bank


def replay(a, res, env, roi, far, ready, case, bank, limits, alt):
    i, j, start, at, _, _, p, _ = case
    camera, rig, stride, lo, hi = res
    a.launch(p['shot'], card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig, a.control_dt, False, camera)
    draw = far.Q.S.draw
    ref = np.array(ready)
    receipt = False
    obs, actions = [], []
    with patch.object(far.Q.S, 'draw', capture.alternate(draw, j) if alt else draw):
        for k in range(start+200):
            q = a.joints.copy()
            _, x, *_ = sensor.step(k, camera, q)
            visible = None if x is None else x.tolist()
            sample = [receipt, visible, q[:5].tolist(), ref[:5].tolist()]
            if k <= start:
                assert sample == p['obs'][k]
            if k < start:
                u = np.asarray(p['actions'][k])
            else:
                if k == start:
                    agent, selected, dist = bank.recall(ref, visible, limits)
                    assert agent is not None
                obs.append(sample)
                rates = agent.command(visible, ref[:5]) if agent.k < agent.rates.shape[1] else np.zeros(5)
                u = np.r_[rates, 0.]
                actions.append(rates.tolist())
            assert abs(u).max() <= .8
            ref = np.clip(ref+stride*u, lo, hi)
            before = len(a.events)
            _, _, done, cap, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
            assert not cap
            receipt = any(e['kind'] == 'legal_return' and e['side'] == 1 for e in a.events[before:])
            if done or (receipt and k >= at):
                break
        else:
            raise ValueError('unresolved exchange')
    return dict(i=i, j=j, alternate=alt, obs=obs, actions=actions, selected=selected, dist=dist,
                branch=agent.branch, read=agent.read, award=receipt, start=start, last=k,
                events=[e for e in a.events if e['step'] >= start])


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import intercept_games as motor
    assert not OUT.exists()
    files = set()
    prior, items = practice(files)
    bank = lessons(prior, items)
    ready = read(native.source.smooth.GAME)['ready']
    stock = motor.game.game.cap.opening
    rows = []
    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        a, res = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for case, pair, _ in items:
                for alt, expected in enumerate(pair):
                    r = replay(a, res, env, roi, far, ready, case, bank, np.array(prior['limits']), bool(alt))
                    required = [e for e in expected['events'] if e.get('side') == -1
                                and e['kind'] in ('contact', 'legal_return')]
                    r['same'] = len(required) == 2 and all(e in r['events'] for e in required)
                    rows.append(r)
                    print(r['i'], alt, r['branch'], r['read'], r['award'], r['same'], cpu(), flush=True)
    study.save(OUT, dict(rows=rows, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
