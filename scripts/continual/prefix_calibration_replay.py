"""CL1757. Independently verify recorded commands, encoders, events and placements."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from .prefix_calibration_native import ROOT, PATH, cpu, read, source


def main():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from . import intercept_games as study, grip_play_replay as verify

    data = read(PATH)
    result = ROOT/'results.json'
    score = json.loads(result.read_text())
    assert score['pins'][str(PATH)]==source.digest(PATH)
    files = [PATH,result,Path(__file__),Path(w.__file__),Path(verify.__file__),Path(far.__file__)]
    records = dict(pins={str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in files},proofs={})
    output = ROOT/'witness.json'
    if output.exists():
        raise FileExistsError(output)

    def importance(name):
        i = int(name.split('-')[0])
        if i>=score['n']:
            return (0,0,-i)
        row = score['rows'][i]['changes']
        return (int(row['primary']['first'] is not None),abs(row['ordinary']['delta']),-i)

    stock = study.game.game.cap.opening
    with (stock.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(data['ready']) as (arena,_),patch.object(w.N,'S',far),
          w.N.course(arena),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(arena.model,'stock')
        arena.max_steps = 1000000
        for key in sorted(data['branches'],key=importance,reverse=True):
            if cpu()>200:
                break
            g = data['branches'][key]
            proof = verify.repeat(w,arena,g)
            records['proofs'][key] = [{k:p[k] for k in ('steps','contacts','count','placements','events')}
                                      for p in proof]
            output.write_text(json.dumps(records,allow_nan=False,indent=2)+'\n')
            print(key,g['returns'],cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
