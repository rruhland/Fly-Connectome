"""CL1665. Continue unchanged through CL914 starts twelve to twenty-three."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

from . import inertial_release_native as native
from .inertial_release_native import ROOT, policy, scoring, cpu

LOCK = 'da65e9e5d6a2956975ab5e27d4bf093d7827fe6065d3d3872f8efd31d905987d'
PREVIOUS = '86fb3c44e165af9d0ca482c101ab62bdca05285fcccec2a634292d5e5ecfb080'


def restore(rows, stride):
    memory = {role:policy.Response(role) for role in policy.MODES}
    for n, g in enumerate(rows):
        assert g['mode']==policy.MODES[n%2] and g['i']==n//2
        model = memory[g['mode']]
        for p in g['points']:
            previous = None
            velocity = np.zeros(5)
            for _, _, q, ref in p['obs']:
                if previous is not None:
                    v = (q-previous)/stride
                    model.observe((ref-previous)/stride, velocity, v)
                    velocity = v
                previous = np.array(q)
    return memory


def run():
    protocol, prior = ROOT/'EXTENSION.md', ROOT/'trials.json.gz'
    assert scoring.digest(protocol)==LOCK and scoring.digest(native.__file__)==PREVIOUS
    assert scoring.digest(policy.__file__)==native.MOTOR
    out = ROOT/'extension.json.gz'
    if out.exists():
        raise FileExistsError(out)

    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read, _write
    from . import intercept_games as study, stroke_replication_deck as roster
    from . import grip_play_replay as verify

    files = {Path(__file__), protocol}
    earlier = study.train.load(prior, files)
    assert len(earlier['rows'])==24
    memory = restore(earlier['rows'], np.array(earlier['limits'][0]))
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    games = study.train.load(native.SOURCE, files)['games']
    deck = study.train.load(roster.DECK, files)['deck']
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    rows = []
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})

    def record():
        _write(out, dict(rows=rows, cpu=cpu(), pins=pins, limits=earlier['limits']))

    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        assert earlier['limits']==[v[:5].tolist() for v in res[2:]]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for i in range(12,24):
                if cpu() >= 315:
                    break
                for mode in policy.MODES:
                    if cpu() >= 334:
                        break
                    player = native.create(study, games, i, memory[mode])
                    row = native.play(a, res, env, roi, study, ready, feed, w, player,
                                      deck, i, games[i])
                    rows.append(dict(row, mode=mode))
                    print(i, mode, games[i]['returns'], row['returns'], round(cpu(),2), flush=True)
                    if mode=='rigid' or cpu() >= 329:
                        record()
            record()
            for row in sorted(rows, key=lambda r: not r['changed']):
                if cpu() >= 346:
                    break
                row['proof'] = verify.repeat(w, a, row)
                print('replay', row['i'], row['mode'], round(cpu(),2), flush=True)
            record()


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run()
