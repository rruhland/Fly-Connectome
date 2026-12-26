"""CL1617. Run the unmodified public player on matched opponent continuations."""
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys

import numpy as np

from . import opponent_pixels

ROOT = Path('artifacts/cl1617_recovery_forks')
SOURCE = Path('artifacts/cl909_intercept_games/carry/live-3.json.gz')
SHIFTS = (0, 6, 12, 18)


def sibling(games, index, shift):
    source = games[index]['points'][0]['card']
    return dict(source, reply_seed=games[index+shift]['points'][0]['card']['reply_seed'])


def frame_record(tick, camera):
    frame = camera.last_frame
    eyes = [opponent_pixels.moments(m) for m in opponent_pixels.read(frame)]
    digest = sha256()
    for k in ('left', 'right'):
        digest.update(frame[k].tobytes())
    return dict(t=tick, crop=camera.last_cropped, digest=digest.hexdigest(),
                centers=None if any(x is None for x in eyes) else [x[:2].tolist() for x in eyes])


def restore(agent, games, i):
    # Only gain and update count carry across games in the CL909 optical player.
    for g in games[:i]:
        for r in g['requests']:
            info = r['revision']
            if 'later' in info:
                agent.player.gain.update(info['weight']*np.array(info['delta']),
                                         np.subtract(info['later'], r['choice']['f']))
                agent.player.memory.n += 1
    assert agent.player.gain.read() == games[i]['requests'][0]['revision']['gain']
    agent.begin((-1, 1)[i%2])
    agent.point()


def run_branch(a, resources, env, roi, study, ready, games, i, shift, witness):
    camera, rig, stride, lo, hi = resources
    game = games[i]
    source, = game['points']
    card = sibling(games, i, shift)
    agent = study.game.player(None, 'carry')
    restore(agent, games, i)
    sensor = roi.observer(rig, a.control_dt, False, camera)
    ref = np.array(ready)
    obs, actions, frames = [], [], []
    receipt = False
    count = 0

    def reset():
        a.launch(source['shot'], card=card)
        a.partner.reset(seed=card['seed'])

    reset()
    for t in range(600):
        q = a.joints.copy()
        n = len(sensor.camera.rows)
        _, x, *_ = sensor.step(t, camera, q)
        if len(sensor.camera.rows) != n:
            frames.append(frame_record(t, sensor.camera))
        x = None if x is None else x.tolist()
        cmd = agent.step(receipt, x, q, ref)
        obs.append([receipt, x, q[:5].tolist(), ref[:5].tolist()])
        u = np.r_[cmd, 0.]
        assert np.max(abs(u)) <= .8
        actions.append(u.tolist())
        ref = np.clip(ref+stride*u, lo, hi)
        before = len(a.events)
        _, _, done, limit, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
        assert not limit
        receipt = any(e['kind']=='legal_return' and e['side']==1 for e in a.events[before:])
        count += int(receipt)
        # The initial serve earns no credit.
        if count == 3 or done:
            break
    else:
        raise RuntimeError('unresolved prefix')
    events = list(a.events)
    native = witness.digest_json(events)
    requests = [{k:r.get(k) for k in ('leg', 'selected_index', 'family', 'selected_sector')}
                for r in a.partner.requests]
    if shift == 0:
        assert actions == source['actions'][:len(actions)]
        assert obs == source['obs'][:len(obs)]
        assert native == witness.digest_json(source['events'][:len(events)])
        assert (game['returns'] >= 2) == (count == 3)
    hits = [e for e in events if e['kind']=='contact' and e['side']==1]
    assert witness.digest_json(hits[0]) == witness.digest_json(source['placements']['delivered'][0]['near_contact'])
    assert actions[:hits[0]['step']] == source['actions'][:hits[0]['step']]
    assert count >= 2
    # Independent native tape reissue without optical or policy calls.
    reset()
    for j, u in enumerate(actions):
        _, _, end, cap, _ = a.exchange(np.array(u), witness.W.motor.MP.FAR_COMMAND)
        assert not cap and end == (done and j+1 == len(actions))
    assert witness.digest_json(a.events) == native
    return dict(i=i, shift=shift, card=card, requests=agent.requests, opponent=requests,
                obs=obs, actions=actions, frames=frames, events=events, verified=native)


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental.tt4_transfer_trial import _read, _write, _hash
    from . import intercept_games as study

    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files = {Path(__file__), ROOT/'PROTOCOL.md', plan, study.DECK,
             Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study, study.game, study.game.game, study.motor,
                 study.revise, study.live, w, w.W, w.N, far, env, env.S.C, stand, stock,
                 roi, roi.ROI, opponent_pixels))
    ready = _read(plan)['ready']
    archive = study.train.load(SOURCE, files)
    games = archive['games']
    assert len(games)==24
    pins = {str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files}
    out = ROOT/'trials.json.gz'
    if out.exists():
        raise FileExistsError(out)
    trials, costs = [], []
    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for i in range(6):
                before = process_time()
                for shift in SHIFTS:
                    row = run_branch(a, res, env, roi, study, ready, games, i, shift, w)
                    trials.append(row)
                    _write(out, dict(pins=pins, rows=trials, cpu=process_time()))
                    print(i, shift, len(row['obs']), process_time(), flush=True)
                    if process_time() > 218:
                        return
                costs.append(process_time()-before)
                if process_time()+max(costs) > 205:
                    break


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run()
