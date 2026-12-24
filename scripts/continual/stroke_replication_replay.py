"""CL914. Reissue four policies independently and balance unique native replays."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys

from . import stroke_replication as run, visual_prediction_replay as prior, grip_play_replay as verify
from .stroke_replication import ROOT, DECK, ROLES, train, digest, game
from .fresh_revision import _write


def groups(games):
    tasks = []
    for i, column in enumerate(zip(*games, strict=True)):
        seen = {}
        for k, g in enumerate(column):
            match = next((j for j in seen if prior.same_physics(column[j], g)), k)
            seen.setdefault(match, []).append(k)
        for k, refs in seen.items():
            tasks.append((sum(len(p['actions']) for p in column[k]['points']), i, refs))
    loads = [0]*4
    partitions = [[] for _ in loads]
    for size, i, refs in sorted(tasks, reverse=True):
        slot = loads.index(min(loads))
        partitions[slot].append((i, refs))
        loads[slot] += size
    return partitions


def play(k):
    return ROOT/ROLES[k]/f'live-{k}.json.gz'


def replay(slot):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    plan = w.G.S.C.NEAR.source.PLAN
    stand = game.game.cap.opening.live.base.stand
    files = {Path(__file__), plan}
    files.update(Path(m.__file__) for m in (run, prior, verify, run.previous, run.previous.replay,
        w, far, w.G.S.C.speed, w.W, w.N, stand))
    deck = train.load(DECK, files)['deck']
    ready = train.worker._read(plan)['ready']
    data = [train.load(play(k), files) for k in range(4)]
    assert [d['role'] for d in data] == list(ROLES)
    with run.context():
        run.previous.replay.check(body.Arm(), data[slot], deck, ready)
    games = [d['games'] for d in data]
    rows = []
    with stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(ready) as (a, _), patch.object(
            w.N, 'S', far), w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([]):
        game.game.cap.opening.geometry(a.model, 'stock')
        a.max_steps = 1000000
        for i, refs in groups(games)[slot]:
            proof = verify.repeat(w, a, games[refs[0]][i])
            rows.append(dict(i=i, roles=refs, proof=proof))
            print(slot, i, refs, flush=True)
    _write(ROOT/f'proof-{slot}.json', dict(rows=rows, role=ROLES[slot], cpu=process_time()-start,
           pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    replay(int(sys.argv[1]))
