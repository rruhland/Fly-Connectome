"""CL1623. Change rival replies after identical missed openings, then cross the onsets."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import resource
import sys

import numpy as np

from . import recovery_forks as forks, recovery_forks_score as scoring

ROOT = Path('artifacts/cl1623_table_context')
LOCK = '3d6043cd5839b324ff7ffdbc7f778a5bdff7b63975eed8e1da52c2e89e47aa10'
PANELS = {914: Path('artifacts/cl914_stroke_replication/carry/live-0.json.gz'),
          1102: Path('artifacts/cl1102_inward_play/original/live-0.json.gz')}
ASSIGN = ((914, 4), (1102, 2), (914, 6), (1102, 5), (914, 11), (1102, 7))
SHIFTS = (0, 6)


def cpu():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+children.ru_utime+children.ru_stime


def eligible(row):
    if len(row['requests']) < 2:
        return False
    tick = row['requests'][1]['tick']
    return len(row['actions']) >= tick+8 and scoring.detail(row)['delivered']


def substitute(own, donor):
    """Matched relative cue time, four borrowed increments then a bounded correction."""
    x = np.array(own, dtype=float)
    y = np.array(donor, dtype=float)
    if len(x)<8 or len(y)<4 or x.shape[1:]!=y.shape[1:]:
        raise ValueError('incomplete onset')
    delta = (x[:4]-y[:4]).mean(axis=0)
    x[:4] = y[:4]
    x[4:8] = np.clip(x[4:8]+delta, -.8, .8)
    return x


def cross(arena, shot, row, donor, witness):
    card = row['card']
    arena.launch(shot, card=card)
    arena.partner.reset(seed=card['seed'])
    start = row['requests'][1]['tick']
    source = donor['requests'][1]['tick']
    actions = np.array(row['actions'])
    actions[start:] = substitute(actions[start:], donor['actions'][source:source+4])
    assert np.max(abs(actions)) <= .8 and not actions[:, 5].any()
    q = []
    paid = 0
    for t in range(600):
        if t == start:
            assert witness.digest_json(arena.events) == witness.digest_json(
                [e for e in row['events'] if e['step'] <= start])
        pose = arena.joints[:5].tolist()
        if t <= start:
            assert pose == row['obs'][t][2]
        q.append(pose)
        u = actions[t] if t<len(actions) else np.zeros(6)
        prior = len(arena.events)
        _, _, end, cap, _ = arena.exchange(u, witness.W.motor.MP.FAR_COMMAND)
        assert not cap
        paid += sum(e['kind']=='legal_return' and e['side']==1 for e in arena.events[prior:])
        if end or paid==3:
            break
    else:
        raise RuntimeError('no resolution')
    assert paid >= 2
    return dict(q=q, actions=actions.tolist(), events=list(arena.events),
                verified=witness.digest_json(arena.events), zero_fill=max(0, len(q)-len(actions)))


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental.tt4_transfer_trial import _read, _write
    from . import intercept_games as study

    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    protocol = ROOT/'PROTOCOL.md'
    assert scoring.digest(protocol) == LOCK
    files = {Path(__file__), protocol, plan, study.DECK,
             Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study, study.train, study.game, study.game.game,
                 study.motor, study.revise, study.live, w, w.W, w.N, far, env, env.S.C, stand, stock,
                 roi, roi.ROI, forks.opponent_pixels, forks, scoring))
    ready = _read(plan)['ready']
    panels = {n:study.train.load(path, files)['games'] for n,path in PANELS.items()}
    for n,games in panels.items():
        assert len(games)==24
        misses = [i for i,g in enumerate(games) if g['returns']==1 and
                  g['points'][0]['placements']['delivered'][1]['near_contact'] is None]
        assert misses==[i for pid,i in ASSIGN if pid==n]
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    out = ROOT/'trials.json.gz'
    if out.exists():
        raise FileExistsError(out)
    trials, costs = [], []

    def record():
        _write(out, dict(pins=pins, rows=trials, cpu=cpu(), costs=costs))
        print(len(trials), cpu(), flush=True)

    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for panel, i in ASSIGN:
                before = cpu()
                if costs and before+max(costs)>213:
                    return
                games = panels[panel]
                for shift in SHIFTS:
                    row = forks.run_branch(arena, res, env, roi, study, ready, games, i, shift, w)
                    trials.append(dict(row, panel=panel))
                    record()
                    if cpu()>222:
                        return
                pair = trials[-2:]
                if all(map(eligible, pair)):
                    for row, donor in zip(pair, reversed(pair)):
                        row['cross'] = cross(arena, games[i]['points'][0]['shot'], row, donor, w)
                        if cpu()>222:
                            record()
                            return
                costs.append(cpu()-before)
                record()


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run()
