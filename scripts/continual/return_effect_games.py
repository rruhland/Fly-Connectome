"""CL1846. Check a fixed learned stroke on complete disjoint historical games."""
from copy import deepcopy
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import json
import os
import sys

import numpy as np

from . import return_effect_direction as signed, forecast_competition as replay
from . import pace_games_deck as deck
from .return_effect_direction import ROOT, policy, run, scoring, read, cpu, pins, digest

BASE = deck.ROOT / 'original/live-1.json.gz'
OUT = ROOT / 'games.json.gz'


def point(self):
    type(self).point(self)
    self.player.leg = 0


def command(self, x, q, ref):
    k = len(self.track)
    if not k:
        self.leg += 1
        self.decided = False
    issued = type(self).command(self, x, q, ref)
    if self.leg <= 1 or k < 6 or k >= len(self.commands) or self.decided:
        return issued
    sample = policy.observe(self.track)
    if sample is None:
        return issued
    assert k == sample[0]
    self.decided = True
    side, new, raw, details = signed.correction(*self.body, self.bank.limits[:, :5],
                                               self.weights, self.origin, self.commands, sample)
    self.entry['feedback'] = dict(k=k, side=side, f=sample[1].tolist(), **details)
    if side < 0:
        self.commands = new
        return new[k]
    return issued


def motor(template, old, i, body, weights):
    bank = template.player.acquired
    actor = deepcopy(template, memo={id(bank): bank})
    actor.point = MethodType(point, actor)
    p = actor.player
    if old is not None:
        p.gain = deepcopy(old.player.gain)
        p.memory.n = old.player.memory.n
    p.command = MethodType(command, p)
    p.body, p.weights = body, weights
    actor.begin((-1, 1)[i % 2])
    return actor


def fit(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    seeds = json.loads(signed.RESULT.read_bytes())
    assert seeds['advance'] and all(digest(k) == v for k, v in seeds['pins'].items())
    files.update((Path(__file__), signed.RESULT, BASE, *map(Path, seeds['pins'])))
    with np.load(scoring.SHIFT) as z:
        shift = z['shift']
    weights = policy.tracking.practice(read(run.native.source.PRACTICE)['games']).weights()
    return (body.Arm(), shift), weights


def play():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study
    assert not OUT.exists()
    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files = {plan, Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study, study.game, study.game.game, study.motor, study.revise,
        study.train, study.live, w, w.W, w.N, far, env, env.S.C, stand, stock, roi, roi.ROI, feed, replay, deck))
    body, weights = fit(files)
    ready = _read(plan)['ready']
    schedule = study.train.load(deck.DECK, files)['deck']
    roster = study.train.load(BASE, files)['games']
    assert [g['points'][0]['card'] for g in roster] == schedule['assessment']
    prior, first, _ = run.public_cases(files)
    seen = {p['card']['id'] for g in prior for p in g['points']}
    seen.update(x[1]['card']['id'] for x in first)
    for src in run.native.source.HISTORY.values():
        seen.update(p['card']['id'] for g in read(src)['games'] for p in g['points'])
    assert seen.isdisjoint(p['card']['id'] for g in roster for p in g['points'])
    locked = pins(files)
    rows, branches = [], {}

    def save(stop=None):
        run.native.study.save(OUT, dict(rows=rows, ready=ready, branches=branches, stop=stop,
                                        pins=locked, cpu=cpu()))

    def branch(actor, i):
        fn = actor.step

        def bounded(*args):
            if cpu() >= 330:
                raise TimeoutError
            return fn(*args)

        actor.step = bounded
        points, count = [], 0
        while True:
            card, shot = feed.serve(schedule, i, len(points))
            p = study.game.game.point(arena, res, env, roi, actor, shot, card, ready,
                                      count, len(points), w.W)
            points.append(p)
            count = p['closing_count']
            if p['reason'] == 'arm_fault':
                del actor.step
                return dict(points=points, returns=count, complete=True, requests=actor.requests,
                            history=actor.player.memory.n)

    core, = os.sched_getaffinity(0)
    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            template = study.game.player(None, 'carry')
            old = None
            for i, base in enumerate(roster):
                actor = motor(template, old, i, body, weights)
                diff = replay.reissue(actor, base, ready)
                g = base
                if diff is not None:
                    if cpu() >= 275:
                        return save([i, 'launch'])
                    print('begin', i, diff, round(cpu(), 2), flush=True)
                    actor = motor(template, old, i, body, weights)
                    try:
                        g = branch(actor, i)
                    except TimeoutError:
                        return save([i, 'unfinished'])
                    replay.check_prefix(base, g, diff)
                    path = ROOT/f'branch-{i}.json.gz'
                    assert not path.exists()
                    run.native.study.save(path, g)
                    branches[str(i)] = digest(path)
                run.native.archive.study.audit.judge(g)
                rows.append(dict(i=i, first=diff, requests=actor.requests, history=actor.player.memory.n))
                old = actor
                print(i, g['returns'], base['returns'], round(cpu(), 2), flush=True)
                save()
    save()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    play()
