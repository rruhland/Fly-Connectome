"""CL636. Public encoder consequences of the actual demonstration commands."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import motion_attention_fit as fit,feedback_forks as fork,offer_capture as source
from .feedback_forks import engine,worker,digest

ROOT = Path('artifacts/cl636_action_sense')


def records(slot,files):
    ids,keys,rates = [x[::16] for x in fit.load(files)]
    path = fit.practice.ROOT/f'case-{slot}.json.gz'
    files.add(path)
    d = worker._read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    for case,row in zip(source.cases(slot,files),d['rows'],strict=True):
        s,p,t,j,r,h = case
        uid = p['card']['id']
        assert (row['id'],row['leg'])==(uid,j) and not s['received'] and not s['latch']
        i, = np.flatnonzero((ids[:,0]==uid)&(ids[:,1]==j))
        u = np.array(row['u'])
        np.testing.assert_array_equal(u[5],rates[i])
        historical = np.zeros_like(u[0])
        n = min(len(u[0]),len(p['actions'])-t)
        historical[:n] = np.array(p['actions'][t:t+n])[:,:5]
        yield case,keys[i],np.concatenate([u,historical[None]]),row['outcomes'],n


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (source,fit,fit.practice,fork,worker,engine,engine.access,
        engine.access.stand,engine.motor,engine.native,engine.native.advance,engine.native.advance.a,
        engine.half_table,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    rows = []
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for (s,p,tick,j,r,h),key,tapes,original,n in records(slot,files):
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                def actor(u):
                    return lambda i,q,ref:u[i]
                out,u,q,steps = fork.evaluate(long,sim,arena,cut,[actor(v) for v in tapes])
                for i,length in enumerate(steps):
                    np.testing.assert_array_equal(u[i,:length],tapes[i,:length])
                    np.testing.assert_array_equal(q[i,0],h['q'])
                n = min(n,steps[-1])
                np.testing.assert_allclose(q[-1,:n],[v[2] for v in p['obs'][tick:tick+n]],atol=1.e-10,rtol=0.)
                side = engine.half_table.outcome(out['legal'],out['landing'])
                hit = out['approach'][:,18]==1
                for k,z in enumerate(original):
                    assert z['side']==side[k] and z['hit']==hit[k]
                engine.check(p,j,dict(side=int(side[-1]),hit=bool(hit[-1])))
                rows.append(dict(id=p['card']['id'],leg=j,key=key.tolist(),steps=steps,checked=n,
                    ref=h['ref'],q=q.tolist(),u=u.tolist(),side=side.tolist()))
                print(slot,len(rows),n,flush=True)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
