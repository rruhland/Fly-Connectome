"""CL1957. Stock camera, direct player and TT2260 to the second award or fault."""
from copy import deepcopy
from pathlib import Path
import os
import sys
from time import thread_time_ns
from unittest.mock import patch

import numpy as np

from . import rally_airtime_transfer as transfer
from .rally_airtime_transfer import ROOT, TRANSFER, CHOSEN, fit, trial, paths, source

OUT = ROOT/'response.json.gz'


def install(template, games, i, restore, arm, shift):
    bank = template.player.acquired
    actor = deepcopy(template, memo={id(bank): bank})
    restore(actor, games, i)
    player = actor.player
    original = player.command

    def command(x, q, ref):
        k = len(player.track)
        u = original(x, q, ref)
        if k != 4 or not transfer.use(len(actor.requests)-1, player.entry['length']):
            return u
        motor = fit.adjust(arm, shift, bank, player.f, player.origin, player.bank.limits)
        player.commands = fit.write(motor, player.commands, player.bank.limits[0, :5], fit.SIZES[CHOSEN])
        return player.commands[k]

    player.command = command
    return actor


def branch(a, resources, env, roi, w, ready, games, i, build, trial_row):
    """The learner receives only its own public stream and credits."""
    camera, rig, stride, lo, hi = resources
    g = games[i]
    src, = g['points']
    actor = build()
    sensor = roi.observer(rig, a.control_dt, False, camera)
    ref = np.array(ready)
    observations, actions, costs = [], [], []
    credit, count = False, 0

    def start():
        a.launch(src['shot'], card=src['card'])
        a.partner.reset(seed=src['card']['seed'])

    start()
    for t in range(600):
        q = a.joints.copy()
        _, x, *_ = sensor.step(t, camera, q)
        x = x.tolist() if x is not None else None
        before = thread_time_ns()
        cmd = actor.step(credit, x, q, ref)
        costs.append(thread_time_ns()-before)
        observations.append([credit, x, q[:5].tolist(), ref[:5].tolist()])
        u = np.r_[cmd, 0.]
        assert np.max(abs(u)) <= .8
        actions.append(u.tolist())
        ref = np.clip(ref+stride*u, lo, hi)
        before = len(a.events)
        _, _, done, limit, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
        assert not limit
        credit = any(e['kind'] == 'legal_return' and e['side'] == 1 for e in a.events[before:])
        count += int(credit)
        if count == 3 or done:
            break
    else:
        raise RuntimeError('unresolved prefix')
    events, placements = list(a.events), deepcopy(a.point_placements())
    digest = w.digest_json(events)
    at = trial_row['at']
    assert actions[:at+4] == src['actions'][:at+4] and observations[:at+5] == src['obs'][:at+5]
    changed = trial_row['branches'][CHOSEN]
    n = min(46, actor.requests[0].get('recovery', at+46)-at, len(actions)-at)
    np.testing.assert_array_equal(changed['tape'][:n], np.array(actions[at:at+n])[:, :5])
    d = placements['delivered'][0]
    assert d['near_landed'] == changed['grades'][0]['win'] == (count >= 2)
    assert w.digest_json(d['far_contact']) == w.digest_json(src['placements']['delivered'][0]['far_contact'])
    assert w.digest_json(d['near_bounce']) == w.digest_json(src['placements']['delivered'][0]['near_bounce'])
    if d['near_contact']:
        first = next(e for e in events if e['kind'] == 'separation' and e.get('collider') == 'learner_racket')
        np.testing.assert_allclose(first['velocity'], changed['grades'][0]['exit'][2:5], atol=1.e-7, rtol=0.)
    # A fresh actor uses the archived public stream with no renderer or teacher.
    other = build()
    for (credit, x, q, ref), u in zip(observations, actions, strict=True):
        v = other.step(credit, x, np.r_[q, 0.], np.r_[ref, 0.])
        np.testing.assert_array_equal(v, u[:5])
    assert other.requests == actor.requests
    # Replay the complete native prefix a second time with no learner or camera.
    start()
    for k, u in enumerate(actions):
        _, _, end, cap, _ = a.exchange(np.array(u), env.S.MP.FAR_COMMAND)
        assert not cap and end == (done and k == len(actions)-1)
    assert w.digest_json(a.events) == digest
    assert w.digest_json(a.point_placements()) == w.digest_json(placements)
    return dict(i=i, award=count-1, card=src['card'], actions=actions, obs=observations, events=events,
                requests=actor.requests, placements=placements, verified=digest, cost_ns=costs)


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt1065_rotary_transfer as body
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study, recovery_forks as forks

    assert os.sched_getaffinity(0) == {3} and not OUT.exists()
    decision = source.read(TRANSFER)
    assert all(source.digest(p) == d for p, d in decision['pins'].items())
    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files = {Path(__file__), TRANSFER, *map(Path, decision['pins']), plan, study.DECK,
             Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study, study.game, study.game.game, study.motor,
                 study.revise, study.live, w, w.W, w.N, far, env, env.S.C, stand, stock,
                 roi, roi.ROI, study.base, study.prior, study.base.game.source, forks))
    ready = _read(plan)['ready']
    arm, shift = body.Arm(), np.load(paths.SHIFT)['shift']
    rows = []
    panels = [(909, source.PRACTICE, source.read(fit.FIT)['rows'])]
    for r, v in zip(panels[0][2], source.read(fit.TRIALS)['rows'], strict=True):
        r['at'] = v['at']
    if decision['passed']:
        panels.append((914, source.HISTORY[914], decision['rows']))
    with study.context(), stand.arena_context():
        env.S.C.worker([3])
        a, res = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        template = study.game.player(None, 'carry')
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for panel, path, tests in panels:
                games = study.train.load(path, files)['games']
                openings = [r for r in tests if not r['j']]
                assert len(openings) == len(games) == 24
                for i, row in enumerate(openings):
                    assert row['i'] == i
                    def build():
                        return install(template, games, i, forks.restore, arm, shift)
                    result = branch(a, res, env, roi, w, ready, games, i, build, row)
                    rows.append(dict(panel=panel, **result))
                    print(panel, i, len(result['actions']), result['award'], round(paths.cpu(), 2), flush=True)
        paths.save(OUT, files, rows=rows)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
