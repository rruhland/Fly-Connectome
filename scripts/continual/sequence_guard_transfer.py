"""CL1930. Replay accepts on three previous public camera archives."""
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import sequence_guard_games as games
from .sequence_guard_games import ROOT, screen, base, gate, cpu, digest, read, pins

PLAN = ROOT/'CONTRAST.md'
LOCK = '885a8e287deea8a788fd032d3be84fc582976214ee7272d232bea3b0aab40624'
OUT = ROOT/'transfer.json.gz'


def matches():
    assert digest(PLAN) == LOCK
    prior = json.loads(screen.OUT.read_bytes())
    for panel, path in screen.ARCHIVES.items():
        originals = read(path)['games']
        for row in prior['rows'][str(panel)]:
            if row['flags']['all'] is not None:
                yield panel, row, originals


def agent(study, forks, originals, i, lessons, build):
    ordinary = study.game.player(None, 'carry')
    forks.restore(ordinary, originals, i)
    player = gate.Match(ordinary, lessons, build)
    player.begin((-1, 1)[i % 2])
    player.point()
    return player


def receive(a, res, env, roi, study, forks, ready, lessons, build, panel, row, originals):
    i, t = row['i'], row['t']
    point, = originals[i]['points']
    player = agent(study, forks, originals, i, lessons, build)
    camera, rig, stride, lo, hi = res
    a.launch(point['shot'], card=point['card'])
    a.partner.reset(seed=point['card']['seed'])
    sensor = roi.observer(rig, a.control_dt, False, camera)
    ref = np.array(ready)
    obs, actions, credits = [], [], 0
    receipt = False
    for k in range(t+200):
        q = a.joints.copy()
        _, x, *_ = sensor.step(k, camera, q)
        visible = None if x is None else x.tolist()
        sample = [receipt, visible, q[:5].tolist(), ref[:5].tolist()]
        rate = player.step(receipt, visible, q, ref)
        u = np.r_[rate, 0.]
        assert abs(u).max() <= .8
        if k <= t:
            assert sample == point['obs'][k], (panel, i, k, sample)
        if k < t:
            assert u.tolist() == point['actions'][k], (panel, i, k)
        else:
            obs.append(sample)
            actions.append(rate.tolist())
        ref = np.clip(ref+stride*u, lo, hi)
        before = len(a.events)
        _, _, done, cap, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
        assert not cap
        receipt = any(e['kind'] == 'legal_return' and e['side'] == 1 for e in a.events[before:])
        if k >= t:
            credits += int(receipt)
        if done or credits >= 2:
            break
    else:
        raise ValueError('No direct result')
    assert any(e['tick'] == t and e['accept'] is not None for e in player.trials)
    return dict(panel=panel, i=i, t=t, j=row['j'], old=row['earlier_win'], tight=row['flags']['tight'],
                trials=player.trials, obs=obs, actions=actions, win=credits >= 2,
                events=[e for e in a.events if e['step'] >= t])


def tight_panel(study, ready, deck, old, lessons, build, court, judge, files):
    from scripts.experimental import tt462_streak_match as feed
    files.add(games.OUT)
    previous = read(games.OUT)
    current = base.player('fixed', old)
    records, changed = [], {}
    def launch(player):
        n = sum(len(p['actions']) for p in candidates['fixed']['points'])
        if previous['cpu']+cpu()+max(18., n*.022+4.) > 408.:
            raise TimeoutError
        return games.play(player, deck, i, ready, court, feed, judge, study.game.game.point)

    with patch.object(gate, 'select', partial(gate.select, radius=.5)):
        for i, previous_row in enumerate(previous['rows']):
            candidates = {name: read(base.path(name, i))['game'] for name in ('fixed', 'original')}
            files.add(base.path('original', i))
            if previous_row['source'] == 'native':
                candidates['primary'] = previous['changed'][str(i)]
            try:
                r, current, g = games.branch(current, i, lessons, build, ready, candidates, launch)
            except TimeoutError:
                break
            if r['source'] == 'native':
                changed[i] = g
            records.append(r)
            print('tight', i, r['source'], r['count'], round(cpu(), 2), flush=True)
    return dict(rows=records, changed=changed)


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import intercept_games as study, recovery_forks as forks
    assert not OUT.exists()
    files = {Path(__file__), PLAN, Path(forks.__file__)}
    lessons, build, deck, old, ready = games.roster(files)
    stock = study.game.game.cap.opening
    rows = []
    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for panel, row, originals in matches():
                r = receive(arena, res, env, roi, study, forks, ready, lessons, build, panel, row, originals)
                print(panel, r['i'], r['old'], r['win'], round(cpu(), 2), flush=True)
                rows.append(r)
            tight = tight_panel(study, ready, deck, old, lessons, build, (arena, res, env, roi), w.W, files)
    screen.practice.study.save(OUT, dict(rows=rows, tight=tight, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
