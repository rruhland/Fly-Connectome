"""CL1107. Replay smooth corrections against the actual native contacts."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import swing_join as study,motion_limits as limits
from .swing_join import source,fit,memory,prior,old,ROLES
from .stroke_attribution import engine,worker,digest

ROOT = source.ROOT


def trials(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (study,limits,source,fit,fit.cam,memory,prior,old,source.capture,
                 engine,engine.access,engine.native,worker,advance,advance.a,t,t.A,long,long.C,long.C.B,
                 long.C.L.F,long.P.cache,long.P.E))
    bank,excluded,_ = prior.training(files)
    forecasts = study.predictions(files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with patch.object(long,'LENGTH',advance.a.LENGTH):
            fn = long.compiled.__wrapped__(False)
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),patch.object(advance,'LEAD',14):
            for s,p,tick,j,r,h in source.cases(slot,files):
                assert p['card']['id'] not in excluded and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                i = int(s['index'][0])
                f = forecasts[i,j]
                assert f['won']==(j<p['offers']-1) and f['label']==r['revision']['later']
                raw,end = study.actions(bank,np.asarray(h['ref']),hand.limits,r,f)
                n = min(46,len(p['actions'])-tick,r.get('recovery',tick+46)-tick)
                np.testing.assert_array_equal(raw[0,:n],np.asarray(p['actions'][tick:tick+n])[:,:5])
                assert np.max(abs(raw))<=.8 and np.isfinite(raw).all()
                assert np.all(raw[:,:4]==raw[0,:4])
                if j:
                    np.testing.assert_allclose(raw[1].sum(0),raw[2].sum(0),atol=1.e-10)
                    np.testing.assert_array_equal(raw[2,end:],raw[1,end:])
                with engine.native.source.surface(arena,sim,engine.LEVELS['regular']):
                    out,tr = limits.collect(arena,sim,cut,long,fn,raw)
                    contact = out['approach'][:,18]==1
                    wins = [out['legal'].astype(bool).tolist()]
                    shot = p['placements']['delivered'][j]
                    assert wins[0][0]==shot['near_landed'] and contact[0]==(shot['near_contact'] is not None)
                    for offset in (-.001,.001):
                        shifted = t.A.shifted(arena,cut,offset)
                        more,_ = advance.extended(arena,sim,shifted,False,raw)
                        wins.append(more['legal'].astype(bool).tolist())
                m = min(18,n,int(np.isfinite(tr[:,:,6]).sum(axis=1).min()))
                q = tr[:,:m,6:11]
                assert m>=5 and np.isfinite(q).all()
                np.testing.assert_allclose(q[0],[x[2][:5] for x in p['obs'][tick:tick+m]],rtol=0.,atol=1.e-8)
                rows.append(dict(game=i,leg=j,id=p['card']['id'],end=end,wins=wins,contact=contact.tolist(),
                                 m=m,command=raw[:,:m].tolist(),q=q.tolist(),stamp=prior.stamp(raw)))
                if j==p['offers']-1:
                    print(slot,i,len(rows),flush=True)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    trials(int(sys.argv[1]))
