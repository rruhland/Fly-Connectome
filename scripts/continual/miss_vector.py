"""CL595. Infer local motion from missed trials for offline practice only."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import edge_teacher as teacher
from .edge_teacher import worker,engine,cuts,digest

ROOT = Path('artifacts/cl595_miss_vector')


TARGETS = (14892,8395,6273,11280,4491)
original = teacher.observe
solve = teacher.propose


def observe(out,pre,plane):
    error,hit,legal,cost = original(out,pre,plane)
    offsets = out['approach'][:,1:4]-out['approach'][:,4:7]
    if hit.sum()<4:
        error.fill(0.)
        good = np.isfinite(offsets).all(1)
        error[good,:3] = offsets[good]/.055
    return error,hit,legal,cost


def propose(x,e,h,y,c,scale):
    assert h.shape[1]==1
    if h.sum()<4:
        h = np.any(e!=0.,axis=2)
    return solve(x,e,h,y,c,scale)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(teacher.__file__),long.C.L.F.CPP}
    files.update(Path(o.__file__) for o in (teacher.geometry,teacher.geometry.impact,engine,worker,cuts,cuts.recorder,
        cuts.revise,cuts.live,engine.access,engine.access.stand,engine.native,advance,advance.a,
        t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    train = worker.training(files)
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for s,p,tick,j,r,h in cuts.cases(slot,files):
                uid = p['card']['id']
                if uid not in TARGETS or j!=p['offers']-1:
                    continue
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                u = cuts.command(train,p,tick,r)
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                def branch(batch,dz):
                    case = cut if not dz else t.A.shifted(a,cut,dz)
                    return advance.extended(a,sim,case,False,batch)
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    row = dict(id=uid,leg=j,clock=r['clock'],stride=hand.limits[0,:5].tolist())
                    result = teacher.search(branch,u,r['clock'],hand.limits[0,:5],'nominal')
                    engine.check(p,j,dict(hit=result['rounds'][0]['hit'][0][0],side=0))
                    row['nominal'] = result
                    rows.append(row)
                    print(slot,uid,result['stable'],result.get('confirm'),flush=True)
    finally:
        a.close()
        stock.close()
    assert rows
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    with patch.multiple(teacher,observe=observe,propose=propose):
        run(int(sys.argv[1]))
