"""CL1655. Active native opening and reply, with independent tape reissue."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

from . import return_curve as curve, table_context as context
from .return_curve import ROOT, MODES
from .table_context import cpu, forks, scoring

SOURCE = context.ROOT/'trials.json.gz'
SOURCE_HASH = '3323509b96cd32a0e6c7bed40702c326b85bbc667499cd1d30c50a5002b4f855'


def branch(a, resources, env, roi, study, ready, games, baseline, mode, witness):
    i, shift = baseline['i'], baseline['shift']
    card = forks.sibling(games, i, shift)
    assert card == baseline['card']
    camera, rig, stride, lo, hi = resources
    agent = study.game.player(None, 'carry')
    forks.restore(agent, games, i)
    sensor = roi.observer(rig, a.control_dt, False, camera)
    ref = np.array(ready)
    obs, actions = [], []
    receipt = False
    count = 0
    pair = handoff = fallback = None

    def reset():
        a.launch(games[i]['points'][0]['shot'], card=card)
        a.partner.reset(seed=card['seed'])

    reset()
    for t in range(600):
        q = a.joints.copy()
        _, x, *_ = sensor.step(t, camera, q)
        x = None if x is None else x.tolist()
        obs.append([receipt, x, q[:5].tolist(), ref[:5].tolist()])
        cmd = agent.step(receipt, x, q, ref)
        if len(agent.requests) == 1:
            j = t-agent.requests[0]['tick']
            if j == 0:
                assert obs == baseline['obs'][:t+1]
                assert actions == baseline['actions'][:t]
                pair, handoff, fallback = curve.opening(agent.player, study.motor)
            if pair is not None:
                cmd = pair[mode][j] if j < len(pair[mode]) else np.zeros(5)
        u = np.r_[cmd, 0.]
        assert np.max(abs(u)) <= .8
        actions.append(u.tolist())
        ref = np.clip(ref+stride*u, lo, hi)
        before = len(a.events)
        _, _, done, limit, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
        assert not limit
        receipt = any(e['kind']=='legal_return' and e['side']==1 for e in a.events[before:])
        count += int(receipt)
        if count == 3 or done:
            break
    else:
        raise RuntimeError('unresolved opening')
    assert agent.requests
    events = list(a.events)
    verified = witness.digest_json(events)
    opponent = [{k:r.get(k) for k in ('leg', 'selected_index', 'family', 'selected_sector')}
                for r in a.partner.requests]
    reset()
    for j, u in enumerate(actions):
        assert a.joints[:5].tolist() == obs[j][2]
        _, _, end, cap, _ = a.exchange(np.array(u), witness.W.motor.MP.FAR_COMMAND)
        assert not cap and end == (done and j+1 == len(actions))
    assert witness.digest_json(a.events) == verified
    return dict(panel=baseline['panel'], i=i, shift=shift, card=card, mode=mode,
                handoff=handoff, fallback=fallback, requests=agent.requests,
                excursion=pair['excursion'].tolist() if pair is not None else None,
                obs=obs, actions=actions, opponent=opponent, events=events, verified=verified)


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental.tt4_transfer_trial import _read, _write
    from . import intercept_games as study

    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    protocol = ROOT/'PROTOCOL.md'
    assert scoring.digest(protocol) == curve.LOCK
    assert scoring.digest(SOURCE) == SOURCE_HASH
    out = ROOT/'trials.json.gz'
    if out.exists():
        raise FileExistsError(out)
    files = {Path(__file__), Path(curve.__file__), protocol, SOURCE}
    old = study.train.load(SOURCE, files)
    assert [(b['panel'],b['i'],b['shift']) for b in old['rows']] == [
        (*a,k) for a in context.ASSIGN for k in context.SHIFTS]
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    panels = {n:study.train.load(path, files)['games'] for n,path in context.PANELS.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    rows = []
    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        arena, resources = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for b in old['rows']:
                for mode in MODES:
                    if cpu() >= 265:
                        return
                    row = branch(arena, resources, env, roi, study, ready, panels[b['panel']], b, mode, w)
                    rows.append(row)
                    _write(out, dict(rows=rows, cpu=cpu(), pins=pins))
                    print(len(rows), row['card']['id'], row['shift'], mode, row['fallback'],
                          len(row['obs']), round(cpu(), 2), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run()
