"""CL1659. Challenge the fixed CL1655 movement on other first replies."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

from . import return_curve as curve, table_context as context
from .table_context import cpu, forks, scoring

ROOT = Path('artifacts/cl1659_curve_retention')
LOCK = '4fa8eaf7fd548d8c5c804650f7286c1617dee299fd02f2dce9103384951ed77e'
FROZEN = '2de34a33ac8ff6c68610007055fab52ab6201287c9b4301864c73811038c057f'


def assignments():
    panels = [[(n,i) for i in range(24) if (n,i) not in context.ASSIGN]
              for n in context.PANELS]
    return [item for pair in zip(*panels, strict=True) for item in pair]


def launch(arena, point):
    card = point['card']
    arena.launch(point['shot'], card=card)
    arena.partner.reset(seed=card['seed'])


def active(arena, res, env, roi, study, ready, games, i):
    camera, rig, stride, lo, hi = res
    point, = games[i]['points']
    agent = study.game.player(None, 'carry')
    forks.restore(agent, games, i)
    sensor = roi.observer(rig, arena.control_dt, False, camera)
    ref = np.array(ready)
    obs, actions = [], []
    receipt = False
    count = 0
    pair = handoff = fallback = None
    launch(arena, point)
    for t in range(600):
        q = arena.joints.copy()
        _, x, *_ = sensor.step(t, camera, q)
        x = None if x is None else x.tolist()
        obs.append([receipt, x, q[:5].tolist(), ref[:5].tolist()])
        cmd = agent.step(receipt, x, q, ref)
        if len(agent.requests)==1:
            j = t - agent.requests[0]['tick']
            if j == 0:
                assert obs == point['obs'][:t+1]
                assert actions == point['actions'][:t]
                pair, handoff, fallback = curve.opening(agent.player, study.motor)
            if pair is not None:
                rates = pair['coupled']
                cmd = rates[j] if j < len(rates) else np.zeros(5)
        u = np.r_[cmd, 0.]
        assert np.max(abs(u)) <= .8
        actions.append(u.tolist())
        ref = np.clip(ref+stride*u, lo, hi)
        before = len(arena.events)
        _, _, done, limit, _ = arena.exchange(u, env.S.MP.FAR_COMMAND)
        assert not limit
        receipt = any(e['kind']=='legal_return' and e['side']==1 for e in arena.events[before:])
        count += int(receipt)
        if count==3 or done:
            break
    else:
        raise RuntimeError('unresolved opening')
    assert agent.requests
    opponent = [{k:r.get(k) for k in ('leg','selected_index','family','selected_sector')}
                for r in arena.partner.requests]
    return dict(i=i, uid=point['card']['id'], handoff=handoff, fallback=fallback, actions=actions,
                excursion=pair['excursion'].tolist() if pair is not None else None,
                obs=obs, requests=agent.requests, opponent=opponent, events=list(arena.events),
                legal=count==3, terminal=bool(done), changed=(count==3)!=(games[i]['returns']>=2))


def verify(arena, witness, point, row):
    launch(arena, point)
    for j,u in enumerate(row['actions']):
        assert arena.joints[:5].tolist() == row['obs'][j][2]
        _, _, end, cap, _ = arena.exchange(np.array(u), witness.W.motor.MP.FAR_COMMAND)
        assert not cap and end == (row['terminal'] and j+1 == len(row['actions']))
    assert witness.digest_json(arena.events) == row['digest']
    row['replayed'] = True


def run():
    protocol = ROOT/'PROTOCOL.md'
    assert scoring.digest(protocol)==LOCK
    assert scoring.digest(curve.__file__)==FROZEN
    out = ROOT/'trials.json.gz'
    if out.exists():
        raise FileExistsError(out)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental.tt4_transfer_trial import _read, _write
    from . import intercept_games as study

    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    prior = curve.ROOT/'results.json'
    assert _read(prior)['advance']
    files = {Path(__file__), Path(curve.__file__), protocol, prior, curve.ROOT/'trials.json.gz'}
    study.train.load(curve.ROOT/'trials.json.gz', files)
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    panels = {n:study.train.load(path, files)['games'] for n,path in context.PANELS.items()}
    roster = assignments()
    assert len(roster)==42 and sum(panels[n][i]['returns']>=2 for n,i in roster)==40
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    rows = []

    def record():
        _write(out, dict(rows=rows, cpu=cpu(), pins=pins))

    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        with patch.object(w.N,'S',far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for panel,i in roster:
                if cpu() >= 280:
                    break
                row = active(arena, res, env, roi, study, ready, panels[panel], i)
                rows.append(dict(row, panel=panel, digest=w.digest_json(row['events']), replayed=False))
                print(len(rows), panel, i, row['uid'], row['changed'], round(cpu(),2), flush=True)
                if len(rows)%8==0:
                    record()
            record()
            for r in sorted(rows, key=lambda x:not x['changed']):
                if cpu() >= 286:
                    break
                verify(arena, w, panels[r['panel']][r['i']]['points'][0], r)
            record()


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run()
