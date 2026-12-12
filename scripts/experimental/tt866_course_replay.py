"""Independent physical replay of the 12 TT864 transferred practice points."""
from pathlib import Path
from unittest.mock import patch
from os import sched_setaffinity
import sys
from . import tt864_transfer_course as T, tt817_mixed_audit as A
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

P,S = A.pilot,T.M.S
ROOT = Path('artifacts/tt866_course_replay')


def run(core):
    ROOT.mkdir(exist_ok=True)
    sched_setaffinity(0,{core})
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    assert _read(T.ROOT/'audit.json')['summary']==_hash(T.ROOT/'summary.json')
    assert s['protocol']==_hash(T.PLAN) and s['transfer']
    files = [Path(m.__file__) for m in (A,A.witness,T,P,T.M,T.W,T.U,T.X.M)]
    files += [T.PLAN,T.ROOT/'summary.json',T.ROOT/'audit.json',Path(__file__)]
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    rows = []
    with (S.C.speed.fast_court(), A.witness.court(ready) as (court,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(P,'family',T.M.L.family),
          P.broadened(court),patch.object(S.M.C.core,'draw',P.draw)):
        court.max_steps = 1000000
        for i,c in enumerate(p['cases']):
            f = T.ROOT/f'carry-{i:02}.json.gz'
            files.append(f)
            assert _hash(f)==s['results']['carry']['files'][i]
            pt = _read(f)['point']
            assert pt['shot']==c['shot'] and pt['card']==c['card']
            out = ROOT/f'replay-{i:02}.json.gz'
            if not out.exists():
                _write(out,dict(source=_hash(f),auditor=_hash(Path(__file__)),**A.replay(court,cad,pt)))
            r = _read(out)
            assert r['source']==_hash(f) and r['auditor']==_hash(Path(__file__))
            a = r['native']
            for k in ('events','actions','placements'):
                assert a[k+'_sha256']==digest_json(pt[k])
            assert a['stats']['near']==pt['closing_count']
            v = a['clearance']
            assert v['clear'] and not v['penetration_samples']
            rows.append(dict(file=_hash(out),assigned=c['card']['id'],controls=a['controls'],
                nearest=v['nearest']['signed_m'],samples=v['native_steps_and_final'],
                paid=a['stats']['near'],replies=a['stats']['answered'],cpu=a['court_reissue_cpu_s']))
            print(i,rows[-1]['paid'],flush=True)
    s = {k:sum(r[k] for r in rows) for k in ('controls','samples','paid','replies','cpu')}
    s['nearest'] = min(r['nearest'] for r in rows)
    print(s)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
                                   rows=rows,**s))


if __name__=='__main__':
    run(int(sys.argv[1]))
