"""CL1634. Recover CL1623's exact second-cue states for offline native grading."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import table_context_score as history
from .table_context import cpu, PANELS
from .recovery_forks_score import digest

ROOT = Path('artifacts/cl1634_late_meeting')
SOURCE = history.ROOT/'trials.json.gz'
LOCK = '0da6b760ff5c4c82115c201c6793a2e2314604f6dcaf52c3e50ffbff8b17b807'


def pins(files):
    return {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in sorted(files)}


def capture(arena, w, long, shot, row, motor):
    card = row['card']
    arena.launch(shot, card=card)
    arena.partner.reset(seed=card['seed'])
    start = row['requests'][1]['tick']
    for tick in range(start):
        last = arena.joints.copy()
        assert last[:5].tolist() == row['obs'][tick][2]
        u = np.array(row['actions'][tick])
        _, _, done, limit, _ = arena.exchange(u, w.W.motor.MP.FAR_COMMAND)
        assert not (done or limit)
    past = [e for e in row['events'] if e['step']<=start]
    assert w.digest_json(arena.events) == w.digest_json(past)
    ref = arena.data.ctrl[arena._arm_ids[1][2]].copy()
    q = arena.joints.copy()
    assert q[:5].tolist() == row['obs'][start][2]
    np.testing.assert_allclose(ref[:5], row['obs'][start][3], rtol=0., atol=1.e-10)
    args = (np.zeros_like(motor.actor.gain),q,last,ref,motor.limits[0])
    cut = long.P.cache._Cut.capture(arena,args)
    assert not cut.received and not long.P.V.table_contact(past,start)
    return dict(state=cut.state, q=q, prev=last, ref=ref, tick=start,
                id=card['id'], shift=row['shift'], events=w.digest_json(past))


def main():
    assert digest(ROOT/'PROTOCOL.md') == LOCK
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as rival
    from scripts.experimental import tt1432_long_cut as long
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as old

    stock = old.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),plan,SOURCE,ROOT/'PROTOCOL.md',*PANELS.values()}
    files.update(Path(m.__file__) for m in (w,w.W,w.N,rival,w.G.S.C.speed,stand,stock,
                 old,history,history.experiment,history.scoring,long,long.P.cache,long.P.V))
    rows = history.load(SOURCE)['rows']
    games = {key:_read(path)['games'] for key,path in PANELS.items()}
    cuts = []
    with (stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',rival),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model,'stock')
        a.max_steps = 1000000
        motor = long.P.T.motor('prior')
        for row in rows:
            assert cpu()<110
            point, = games[row['panel']][row['i']]['points']
            cuts.append(capture(a,w,long,point['shot'],row,motor))
            print(len(cuts),round(cpu(),2), flush=True)
    assert len(cuts)==12
    path = ROOT/'cuts.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream,**{k:np.stack([c[k] for c in cuts]) for k in cuts[0]})
    record = dict(pins=pins(files|{path}), cpu=cpu())
    with (ROOT/'capture.json').open('x') as stream:
        json.dump(record,stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
