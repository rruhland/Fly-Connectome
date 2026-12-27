"""CL1665. Complete all remaining scheduled roles after the extension CPU cutoff."""
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch

import numpy as np

from . import inertial_release_extend as extension, inertial_release_score as score
from .inertial_release_extend import ROOT, native, policy, scoring, cpu, restore

LOCK = 'f81c2f34d9864aa7faf6b58da611c4087139b59c3afe0ed23e09b5511cfea0bc'
SOURCES = [score.TRIALS, ROOT/'extension.json.gz']
OUT = ROOT/'completion.json.gz'


def run():
    manifest = ROOT/'COMPLETION.md'
    assert scoring.digest(manifest)==LOCK
    assert scoring.digest(policy.__file__)==native.MOTOR
    assert scoring.digest(native.__file__)==extension.PREVIOUS
    if OUT.exists():
        raise FileExistsError(OUT)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read, _write
    from . import intercept_games as study, stroke_replication_deck as roster

    files = {Path(__file__), manifest}
    batches = [study.train.load(p, files) for p in SOURCES]
    earlier = [r for d in batches for r in d['rows']]
    limits = batches[0]['limits']
    memory = restore(earlier, np.array(limits[0]))
    stock = study.game.game.cap.opening
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    games = study.train.load(native.SOURCE, files)['games']
    deck = study.train.load(roster.DECK, files)['deck']
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    rows = []
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        assert limits==[v[:5].tolist() for v in res[2:]]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for k in range(len(earlier),48):
                i, j = divmod(k,2)
                mode = policy.MODES[j]
                player = native.create(study, games, i, memory[mode])
                row = native.play(a, res, env, roi, study, ready, feed, w, player,
                                  deck, i, games[i])
                rows.append(dict(row, mode=mode))
                print(i, mode, games[i]['returns'], row['returns'], round(cpu(),2), flush=True)
                _write(OUT, dict(rows=rows, cpu=cpu(), pins=pins, limits=limits))


def full():
    result = score.report([*SOURCES,OUT])
    old = json.loads((ROOT/'results.json').read_text())
    n = len(old['rows'])
    assert len(result['rows'])==24 and old['rows']==result['rows'][:n]
    result['panels']['completion'] = score.panel(result['rows'][n:])
    with (ROOT/'full.json').open('x') as f:
        json.dump(result,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(result['panels']['pooled']['comparisons'],result['prediction'],flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if sys.argv[1:]==['score']:
        full()
    else:
        run()
