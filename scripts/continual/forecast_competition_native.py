"""CL1744. Reissue complete games or run missing camera and opponent trajectories."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch
import gzip
import json
import os
import resource
import sys

import numpy as np

from . import forecast_competition as motor
from . import stroke_replication_deck, inward_play_deck

ROOT = motor.ROOT
PANELS = {914:stroke_replication_deck, 1102:inward_play_deck}
SOURCES = {
    'ordinary914': stroke_replication_deck.ROOT/'carry/live-0.json.gz',
    'ordinary1102': inward_play_deck.ROOT/'original/live-0.json.gz',
    'reset914': stroke_replication_deck.ROOT/'reset/live-1.json.gz',
    'raw1102': Path('artifacts/cl1574_packet_reply/practice/live-0.json.gz'),
}


def cpu():
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+kids.ru_utime+kids.ru_stime


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def write(path, data):
    raw = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def archive():
    return {name:read(p)['games'] for name,p in SOURCES.items()}


def pool(data, panel, i):
    ordinary = data['ordinary'+str(panel)][i]
    rows = {'ordinary'+str(panel):ordinary}
    card = ordinary['points'][0]['card']
    for key in ['reset914','raw1102']:
        for g in data[key]:
            first = g['points'][0]
            if card == first['card']:
                assert first['shot']==ordinary['points'][0]['shot']
                rows[key] = g
    return rows


@contextmanager
def native(study, files):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read

    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files.update((plan, Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')))
    files.update(Path(m.__file__) for m in (study, study.game, study.game.game, study.motor,
        study.revise, study.train, study.live, w, w.W, w.N, far, env, env.S.C, stand, stock, roi, roi.ROI,
        feed, motor, motor.cal, motor.cal.cam, *PANELS.values()))
    ready = _read(plan)['ready']
    decks = {k:study.train.load(m.DECK, files)['deck'] for k,m in PANELS.items()}
    files.update(study.train.ROOT/f'train-{j}.npz' for j in range(4))
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        arena,res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        with patch.object(w.N,'S',far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            def play(agent, panel, i):
                step = agent.step

                def bounded(*args):
                    if cpu()>192:
                        raise TimeoutError
                    return step(*args)

                agent.step = bounded
                points = []
                count = 0
                while True:
                    card, shot = feed.serve(decks[panel], i, len(points))
                    point = study.game.game.point(arena,res,env,roi,agent,shot,card,ready,
                                                 count,len(points),w.W)
                    point.pop('times')
                    points.append(point)
                    count = point['closing_count']
                    if point['reason']=='arm_fault':
                        break
                return dict(points=points, complete=True, returns=count, requests=agent.requests)
            yield study.game.player(None, 'carry'), ready, play


def run():
    from . import intercept_games as study

    protocol = ROOT/'PROTOCOL.md'
    assert digest(protocol)==motor.LOCK
    path = ROOT/'branches.json.gz'
    if path.exists():
        raise FileExistsError(path)
    files = {protocol, Path(__file__), *SOURCES.values()}
    data = archive()
    rows,branches = [],{}
    histories = {panel:motor.Surprise() for panel in PANELS}
    with native(study, files) as (template, ready, play):
        pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in sorted(files)}

        def save(blocked=None):
            write(path, dict(ready=ready,rows=rows,branches=branches,blocked=blocked,pins=pins))

        for i in range(24):
            for panel in PANELS:
                candidates = pool(data, panel, i)
                original = next(iter(candidates.values()))
                for role in motor.ROLES:
                    prior = histories[panel] if role=='carry' else motor.Surprise(role=='fixed')
                    first = None
                    for key, game in candidates.items():
                        agent = motor.actor(template, i, prior)
                        different = motor.reissue(agent, game, ready)
                        if key.startswith('ordinary'):
                            first = different
                        if different is None:
                            break
                    else:
                        if cpu()>160:
                            return save([panel,i,role,'launch'])
                        key = f'{panel}-{i}-{role}'
                        agent = motor.actor(template, i, prior)
                        print('starting', key, round(cpu(),2), flush=True)
                        try:
                            game = play(agent,panel,i)
                        except TimeoutError:
                            return save([panel,i,role,'running'])
                        for a,b in zip(original['points'],game['points']):
                            assert a['card']==b['card'] and a['shot']==b['shot']
                        branches[key] = candidates[key] = game
                        print('complete', key, game['returns'], round(cpu(),2), flush=True)
                    if first is not None:
                        motor.check_prefix(original,game,first)
                    if role=='carry':
                        histories[panel] = agent.player.surprise
                    rows.append(dict(panel=panel,i=i,role=role,source=key,first=first))
                print(panel,i,[r['source'] for r in rows[-3:]],round(cpu(),2),flush=True)
                if any(r['source'] in branches for r in rows[-3:]):
                    save()
        save()


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    run()
    print('cpu',cpu())
