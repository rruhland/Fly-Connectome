"""CL579. Validate all tape pairs at five heights, including intermediate arrivals."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import os
import sys
import numpy as np
from . import margin_readout as prior
from .edge_teacher import CHECKS,engine,cuts,digest,worker


ROOT = Path('artifacts/cl579_imitation_audit')


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    path = prior.ROOT/f'case-{slot}.json.gz'
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(prior.__file__),path,long.C.L.F.CPP,Path('scripts/continual/edge_teacher.py')}
    files.update(Path(o.__file__) for o in (engine,worker,cuts,cuts.recorder,cuts.revise,cuts.live,
        engine.access,engine.access.stand,engine.native,advance,advance.a,
        t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    source = worker._read(path)
    assert all(digest(k)==v for k,v in source['pins'].items())
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for example,row in zip(cuts.cases(slot,files),source['rows'],strict=True):
                s,p,tick,j,r,h = example
                uid = p['card']['id']
                assert (uid,j)==(row['id'],row['leg'])
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                batch = np.array(row['u'])[[0,3]]
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    awards = np.stack([advance.extended(a,sim,cut if not dz else t.A.shifted(a,cut,dz),
                                False,batch)[0]['legal'] for dz in CHECKS],axis=1).astype(bool)
                for v,i in zip(awards,(0,3),strict=True):
                    target = row['outcomes'][i]
                    assert bool(v[0])==bool(target['side']) and v[:3].all()==target['stable']
                rows.append(dict(id=uid,leg=j,game=int(s['index'][0]),award=awards.tolist()))
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
