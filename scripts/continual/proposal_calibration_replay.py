"""CL1763. Separate native replay of selected new games if affordable."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

from .proposal_calibration_native import ROOT, PATH, cpu, read, source


def main(limit):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from . import intercept_games as study, grip_play_replay as verify

    data = read(PATH)
    result = ROOT/'results.json'
    score = json.loads(result.read_text())
    assert score['pins'][str(PATH)]==source.digest(PATH)
    files = [PATH,result,Path(__file__),Path(w.__file__),Path(verify.__file__),Path(far.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in files}
    records = dict(pins=pins,limit=limit,proofs={})
    output = ROOT/'witness.json'
    if output.exists():
        raise FileExistsError(output)
    stock = study.game.game.cap.opening
    with (stock.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(data['ready']) as (arena,_),patch.object(w.N,'S',far),
          w.N.course(arena),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(arena.model,'stock')
        arena.max_steps = 1000000
        for key in ('15-proposal','15-monitor','9-proposal'):
            if cpu()>limit:
                break
            game = data['branches'][key]
            proof = verify.repeat(w,arena,game)
            records['proofs'][key] = [{k:p[k] for k in ('steps','contacts','count','placements','events')}
                                      for p in proof]
            output.write_text(json.dumps(records,allow_nan=False,indent=2)+'\n')
            print(key,game['returns'],cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main(int(sys.argv[1]))
