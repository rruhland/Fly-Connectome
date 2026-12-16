"""CL303. Evaluate the CL302 motor in native physics. No policy imports these labels."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import moving_contact as replay
from .moving_contact import base,tool,drop,_write,_read,digest

ROOT = Path('artifacts/cl303_exit_audit')


def trial(a,body,sim,long,s,u):
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    with patch.object(base.timing.advance,'LEAD',14):
        return base.timing.advance.extended(a,sim,c,bool(s['latch']),u)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2160_deep_contact as view,tt2161_face_audit as face
    start = process_time()
    path = replay.ROOT/f'case-{slot}.json.gz'
    d = _read(path)
    assert all(digest(p)==v for p,v in d['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),path,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (replay,base,base.source,tool,base.access,base.timing.advance,
                base.timing.advance.a,t,long,view,face))
    inputs = {r['launch']:s for p,s,r,_,_ in base.source.inputs(files)}
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,_ = tool.setup(t,core,drop.table.ANGLES[slot]/tool.STEP,files)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for r in d['rows']:
                s = inputs[r['launch']]
                u = np.array([x['u'] for x in r['trials']])
                y,m = trial(a,body,sim,long,s,u)
                sides = tool.half_table.outcome(y['legal'].astype(bool),y['landing'])
                np.testing.assert_array_equal(sides,[x['side'] for x in r['trials']])
                ap = y['approach']
                np.testing.assert_array_equal(ap[:,18]==1,[x['hit'] for x in r['trials']])
                f = face.features(ap,m)
                for i,x in enumerate(r['trials']):
                    record = dict(panel=r['panel'],launch=r['launch'],slot=slot,role=x['key'],sign=x['sign'],
                                  start=r['start'],side=x['side'],hit=x['hit'],requested=[.6*x['sign'],4.2,1.8])
                    if x['hit']:
                        assert x['tick']==60*ap[i,0]
                        n = f['normal'][i]
                        np.testing.assert_allclose(n@n,1.)
                        post = y['exit'][i]
                        record.update(tick=x['tick'],normal=n.tolist(),surface=float(f['speed'][i]),
                                      center=float(m[i,12:15]@n),radius=float(f['radial'][i]),
                                      face=bool(f['face'][i]),incoming=m[i,3:6].tolist(),exit=post.tolist())
                    rows.append(record)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
