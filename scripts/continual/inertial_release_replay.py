"""CL1665. Post hoc native witness for the extension's long unmatched game."""
from pathlib import Path
import sys
from unittest.mock import patch

from .inertial_release_native import ROOT, scoring, cpu


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental.tt4_transfer_trial import _read, _write
    from . import intercept_games as study, grip_play_replay as verify

    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__), plan, Path(w.__file__), Path(verify.__file__), Path(far.__file__)}
    rows = study.train.load(ROOT/'extension.json.gz', files)['rows']
    game, = [r for r in rows if (r['mode'],r['i'])==('updating',21)]
    assert game['returns']==30
    out = ROOT/'witness.json'
    if out.exists():
        raise FileExistsError(out)
    stock = study.game.game.cap.opening
    ready = _read(plan)['ready']
    with (stock.live.base.stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,_), patch.object(w.N,'S',far), w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        proof = verify.repeat(w,a,game)
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    _write(out,dict(i=21,mode='updating',proof=proof,cpu=cpu(),pins=pins))
    print(proof[-1]['count'],cpu())


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run()
