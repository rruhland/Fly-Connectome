"""CL1108. Measure approach execution and the resulting legal returns."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import lag_pulse as study,swing_trials as shared,landing_freedom as flags
from .lag_pulse import ROOT,ROLES,K
from .swing_trials import memory,prior,old,engine,worker,digest,limits
from .stroke_attribution import states,load


def batch_for(s,p,t,j,r,h,bank,bounds):
    f = np.array(r['choice']['f'])
    start = np.array(h['ref'][:5])
    u = old.replay(bank,f,start,bounds,r['revision'])
    np.testing.assert_array_equal(u[:K],np.array(p['actions'][t:t+K])[:,:5])
    idx,w = memory.address(bank[0],f)
    end = int(max(7.,60*f[2]+(w@bank[1][idx])[10]))-1
    q = np.array(p['obs'][t+K][2][:5])
    return study.candidates(u,start,bounds,q,end),end


def trials(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (study,limits,states,states.capture,shared,flags,memory,prior,old,
                 engine,engine.access,engine.native,worker,advance,advance.a,t,t.A,long,long.C,long.C.B,
                 long.C.L.F,long.P.cache,long.P.E))
    bank,excluded,_ = prior.training(files)
    ref = load(flags.ROOT/f'case-{slot}.json.gz',files)['rows']
    base = load(states.ROOT/f'case-{slot}.json.gz',files)['rows']
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with patch.object(long,'LENGTH',advance.a.LENGTH):
            fn = long.compiled.__wrapped__(False)
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),patch.object(advance,'LEAD',14):
            for a,b,case in zip(ref,base,states.cases(slot,files),strict=True):
                s,p,tick,j,r,h = case
                i = int(s['index'][0])
                assert (i,j)==(a['game'],a['leg'])==(b['game'],b['leg'])
                if 'wins' not in a:
                    continue
                assert p['card']['id'] not in excluded and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                raw,end = batch_for(*case,bank,hand.limits[:,:5])
                with engine.native.source.surface(arena,sim,engine.LEVELS['regular']):
                    out,tr = limits.collect(arena,sim,cut,long,fn,raw)
                    wins = [out['legal'].astype(bool).tolist()]
                    contact = out['approach'][:,18]==1
                    for offset in (-.001,.001):
                        shifted = t.A.shifted(arena,cut,offset)
                        more,_ = advance.extended(arena,sim,shifted,False,raw)
                        wins.append(more['legal'].astype(bool).tolist())
                assert [x[0] for x in wins]==[x[0] for x in b['wins']]
                n = min(end+2,len(p['actions'])-tick,int(np.isfinite(tr[:,:,6]).sum(axis=1).min()))
                assert n>K and np.isfinite(tr[:,:n,6:11]).all()
                q = tr[:,:n,6:11]
                np.testing.assert_allclose(q[0,:K+1],[x[2][:5] for x in p['obs'][tick:tick+K+1]],atol=1.e-8,rtol=0)
                rows.append(dict(index=[i,j],end=end,wins=wins,contact=contact.tolist(),m=n,
                                 command=raw[:,:n].tolist(),q=q.tolist(),stamp=prior.stamp(raw)))
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    trials(int(sys.argv[1]))
