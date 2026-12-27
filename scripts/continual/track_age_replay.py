"""CL1751. Independently replay the two direct saves and largest downstream loss."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from .track_age_native import ROOT, PATH, cpu, read, screen


def main():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from . import intercept_games as study, grip_play_replay as verify

    source = read(PATH)
    score = ROOT/'results.json'
    report = json.loads(score.read_text())
    assert report['pins'][str(PATH)]==screen.digest(PATH)
    positive = [r for r in report['rows'] if r['vs']['ordinary']['direct']==1]
    selected = sorted(positive,key=lambda r:r['scores']['early'])
    selected.append(min(report['rows'],key=lambda r:r['vs']['ordinary']['delta']))
    stock = study.game.game.cap.opening
    files = [PATH,score,Path(__file__),Path(w.__file__),Path(verify.__file__),Path(far.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):screen.digest(p) for p in files}
    records = dict(pins=pins,proofs={})
    out = ROOT/'witness.json'
    assert not out.exists()
    with (stock.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(source['ready']) as (arena,_),patch.object(w.N,'S',far),
          w.N.course(arena),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(arena.model,'stock')
        arena.max_steps = 1000000
        for row in selected:
            key = str(row['i'])+'-early'
            game = source['branches'][key]
            if cpu()>53:
                break
            proof = verify.repeat(w,arena,game)
            records['proofs'][key] = [{k:p[k] for k in ('steps','contacts','count','placements','events')}
                                      for p in proof]
            out.write_text(json.dumps(records,allow_nan=False,indent=2)+'\n')
            print(key,game['returns'],cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
