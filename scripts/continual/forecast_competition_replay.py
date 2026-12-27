"""CL1744. Independent native command witnesses on selected changed trajectories."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

from .forecast_competition_native import ROOT, read, cpu, digest


def main():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from . import intercept_games as study, grip_play_replay as verify

    path = ROOT/'branches.json.gz'
    source = read(path)
    stock = study.game.game.cap.opening
    files = [path,ROOT/'AUDIT.md',Path(__file__),Path(w.__file__),Path(verify.__file__),Path(far.__file__)]
    records = dict(pins={str(f):digest(f) for f in files},proofs={})
    out = ROOT/'witness.json'
    assert not out.exists()
    with (stock.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(source['ready']) as (arena,_),patch.object(w.N,'S',far),
          w.N.course(arena),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(arena.model,'stock')
        arena.max_steps = 1000000
        for key in ('1102-13-carry','1102-13-reset','1102-12-carry'):
            game = source['branches'][key]
            if cpu()>34:
                break
            proof = verify.repeat(w,arena,game)
            records['proofs'][key] = [{k:p[k] for k in ('steps','contacts','count','placements','events')}
                                      for p in proof]
            out.write_text(json.dumps(records,allow_nan=False,indent=2)+'\n')
            print(key,game['returns'],cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
