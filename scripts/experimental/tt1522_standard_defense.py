"""Finish the separate TT478 development-point check from TT1521."""
from pathlib import Path
from . import tt1521_replies as J
from .tt4_transfer_trial import _hash,_read,_write
ROOT = Path('artifacts/tt1522_standard_defense')


def run():
    ROOT.mkdir(exist_ok=True)
    src = ROOT.parent/'tt478_short_footwork/development.json.gz'
    pt = _read(src)['rows'][0]['new_point']
    ready = _read(J.G.S.C.NEAR.source.PLAN)['ready']
    with J.G.S.C.speed.fast_court(),J.W.court(ready) as (a,cad),J.old.enabled([]):
        a.max_steps = 1000000
        r = J.check(a,cad,pt)
    files = [Path(__file__),Path(J.__file__),Path(J.fix.__file__),Path(J.old.__file__),src]
    _write(ROOT/'replay.json.gz',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
           source=str(src),row=r))
    print(r['launch'],r['exact'],r['before'],r['after']['stats'],flush=True)


if __name__=='__main__':
    run()
