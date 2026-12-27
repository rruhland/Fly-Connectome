"""CL1777. Full active camera starts on the original stock table."""
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
from time import process_time
import resource
import sys
from unittest.mock import patch

import numpy as np

from . import rally_reuse_screen as screen
from .rally_reuse_screen import ROOT, HISTORY, policy, pins, read, digest

OUT = ROOT/'games.json.gz'
MAIN = ('update', 'fixed')


def cpu():
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+kids.ru_utime+kids.ru_stime


def make(template, games, i, timing, practice, pace, forks):
    """Use the CL930 motor. Even on a wait, store one packet until the cue."""
    class Player(pace.Player):
        def prepare(self, x, ref):
            if not self.preparing:
                self.first = np.asarray(x).copy()
                self.estimate = self.timing.choose(x)
                self.use = self.timing.early(self.estimate)
                if not self.use:
                    self.lead = 0
            if self.use:
                return super().prepare(x, ref)
            self.preparing = True
            self.lead += 1
            return np.zeros(5)

        def cue(self, h, sign):
            available = self.preparing
            if available and not self.use:
                self.preparing = False
            super().cue(h, sign)
            if available:
                target = policy.waiting(self.acquired, self.f)
                self.entry['effort'] = dict(n=len(self.timing.pairs), early=self.use, lead=self.lead,
                    packet=self.first.tolist(), expected=self.estimate.tolist(), target=target.tolist())
                self.timing.observe(self.first, target)

    bank = template.player.acquired
    agent = pace.Rally.__new__(pace.Rally)
    agent.player = p = Player.__new__(Player)
    p.__dict__.update(deepcopy(vars(template.player), memo={id(bank): bank}))
    p.condition, p.samples, p.preparing = 'fixed', practice, False
    p.timing = deepcopy(timing)
    p.timing.start()
    forks.restore(agent, games, i)
    return agent


def assignments():
    for roles in (MAIN, ('reset',)):
        for panel in HISTORY:
            for i in range(24):
                for role in roles:
                    yield panel, i, role


def offered(agent):
    return [r['revision']['effort'] for r in agent.requests if 'effort' in r['revision']]


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    gate = json.loads(screen.SCREEN.read_bytes())
    assert gate['advance'] and all(digest(k) == v for k, v in gate['pins'].items())
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study, pace_games as pace, recovery_forks as forks
    from . import forecast_competition as replay, forecast_competition_native as prior

    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    plan = env.S.C.NEAR.source.PLAN
    files = {plan, Path(__file__), screen.SCREEN, *map(Path, gate['pins']),
             Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study, pace, pace.pace, pace.pace.vision, forks,
        study.game, study.game.game, study.motor, study.revise, study.train, study.live, w, w.W,
        w.N, far, env, env.S.C, stand, stock, roi, roi.ROI, feed, replay, prior, *prior.PANELS.values()))
    ready = _read(plan)['ready']
    decks = {k: study.train.load(m.DECK, files)['deck'] for k, m in prior.PANELS.items()}
    originals = {k: read(path)['games'] for k, path in HISTORY.items()}
    for panel, games in originals.items():
        assert [g['points'][0]['card'] for g in games] == decks[panel]['assessment']
    old = read(screen.PRACTICE)['games']
    core, = os.sched_getaffinity(0)
    records, branches = [], {}
    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        template = study.game.player(None, 'carry')
        bank = template.player.acquired
        practice = pace.practice(old, bank)
        labels = policy.practice(old, bank)
        assert len(practice) == len(labels) == 159
        priors = {r: policy.Timing(labels, r) for r in (*MAIN, 'reset')}
        assert priors['update'].limit == gate['limit']
        locked = pins(files)

        def save(blocked=None):
            data = dict(pins=locked, ready=ready, n=len(records), rows=records, branches=branches,
                        blocked=blocked, cpu=cpu())
            temp = OUT.with_suffix('.tmp')
            raw = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
            temp.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
            temp.replace(OUT)

        def play(agent, panel, i):
            fn = agent.step

            def bounded(*args):
                if cpu() > 560:
                    raise TimeoutError
                return fn(*args)

            agent.step = bounded
            points, count = [], 0
            while True:
                card, shot = feed.serve(decks[panel], i, len(points))
                p = study.game.game.point(arena, res, env, roi, agent, shot, card, ready,
                                          count, len(points), w.W)
                points.append(p)
                count = p['closing_count']
                if p['reason'] == 'arm_fault':
                    return dict(points=points, complete=True, requests=agent.requests, returns=count)

        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for panel, i, role in assignments():
                games = originals[panel]
                base = games[i]
                name = f'{panel}-{i}-'
                choices = dict(stock=base)
                choices.update({k: g for k, g in branches.items() if k.startswith(name)})
                first = None
                for key, g in choices.items():
                    agent = make(template, games, i, priors[role], practice, pace, forks)
                    mismatch = replay.reissue(agent, g, ready)
                    if key == 'stock':
                        first = mismatch
                    if mismatch is None:
                        break
                else:
                    if cpu() > 510:
                        return save([panel, i, role, 'launch'])
                    key = name+role
                    print('begin', key, first, round(cpu(), 2), flush=True)
                    agent = make(template, games, i, priors[role], practice, pace, forks)
                    try:
                        g = play(agent, panel, i)
                    except TimeoutError:
                        return save([panel, i, role, 'incomplete'])
                    assert all(a['card'] == b['card'] and a['shot'] == b['shot']
                               for a, b in zip(g['points'], base['points']))
                    branches[key] = g
                if first is not None:
                    replay.check_prefix(base, g, first)
                priors[role] = agent.player.timing
                efforts = offered(agent)
                records.append(dict(panel=panel, i=i, role=role, source=key, first=first,
                                    lessons=efforts, n=len(priors[role].pairs)))
                print(panel, i, role, key, base['returns'], g['returns'], len(efforts),
                      sum(e['early'] for e in efforts), round(cpu(), 2), flush=True)
                if key == name+role:
                    save()
            save()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
    print('total', cpu(), flush=True)
