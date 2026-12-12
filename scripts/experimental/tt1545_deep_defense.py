"""Test the unchanged TT1520 partner fallback on the new TT1543 miss."""
from pathlib import Path
from time import process_time
from . import tt1521_replies as C, tt1543_late_response as F
from .tt4_transfer_trial import _read,_write,_hash
ROOT = Path('artifacts/tt1545_deep_defense')


def run():
    ROOT.mkdir(exist_ok=True)
    start = process_time()
    f = F.ROOT/'fixed-07.json.gz'
    assert _read(F.ROOT/'fixed.json')['files'][7]==_hash(f)
    p = _read(f)['points'][0]
    assert p['card']['id']==8721 and p['events'][-1]['reason']=='second_bounce'
    files = [Path(__file__),Path(C.__file__),Path(C.fix.__file__),Path(C.spin.__file__),f,
             F.PLAN,F.ROOT/'fixed.json']
    ready = _read(C.G.S.C.NEAR.source.PLAN)['ready']
    with (C.G.S.C.speed.fast_court(),C.W.court(ready) as (a,cad),
          C.R.N.T.course(a),C.spin.enabled(a),C.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        row = C.check(a,cad,p)
    print(row['exact'],row['before'],row['after']['stats'],[r['n'] for r in row['transitions']])
    _write(ROOT/'receipt.json.gz',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
        for f in files},row=row,cpu=process_time()-start))


if __name__=='__main__':
    run()
