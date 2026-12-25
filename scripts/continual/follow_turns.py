"""CL1010. Compare early and extended measured motion in the same native shots."""
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import early_phase as earlier
from .early_phase import drive,engine,states,worker,load,digest,job,practice

ROOT = Path('artifacts/cl1010_follow_turns')
ROLES = ('lead0','carry','late_prefix')


def measure(q):
    v = np.diff(q,axis=0)*60
    adjacent = (v[1:]*v[:-1]<0)&(np.minimum(abs(v[1:]),abs(v[:-1]))>.06)
    turns = []
    for speed in v.T:
        active = np.flatnonzero(abs(speed)>.06)
        turns.append(active[1:][np.diff(np.sign(speed[active]))!=0].tolist())
    assert np.linalg.norm(v)>0
    return dict(adjacent=int(adjacent.sum()),times=turns,
                ratio=float(np.linalg.norm(np.diff(v,n=2,axis=0))*3600/np.linalg.norm(v)))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (earlier,job,practice,drive,drive.native,drive.advance,
        drive.advance.a,states,states.capture,engine,worker,engine.access,engine.access.stand,
        engine.native,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    choices = load(earlier.ROOT/'results.json',files)['switch']['choices']
    inputs = sorted([r for i in range(4) for r in load(practice.ROOT/f'case-{i}.json.gz',files)['rows']],
                    key=lambda r:(r['game'],r['leg']))
    tape = {(r['id'],r['leg']):(j,np.array(r['tape'])) for j,r in enumerate(inputs)}
    known = {(r['id'],r['leg'],r['body']):r for r in load(earlier.ROOT/f'case-{slot}.json.gz',files)['rows']}
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    records = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for s,p,tick,j,r,h in states.cases(slot,files):
                key = p['card']['id'],j
                if key not in tape:
                    continue
                index,u = tape[key]
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    for i,(factor,lag) in enumerate(practice.BODIES):
                        ref = known.pop((*key,i))
                        assert r['clock']==ref['clock']
                        act = [choices[k][index][i] for k in ROLES]
                        batch = np.stack([earlier.advance(u,z,r['clock']) if z<=3
                                          else job.adjust(u,z-3,r['clock']) for z in act])
                        with drive.scale(sim,factor):
                            q,out = drive.native.execute(a,sim,long,hand,s,14,drive.deliver(batch,lag))
                        q[:,0] = s['q'][:5]
                        np.testing.assert_array_equal(out['legal'],[ref['wins'][z][0] for z in act])
                        n = ref['n']
                        m = int(np.isfinite(q).all(axis=(0,2)).cumprod().sum())-1
                        assert n<=m<=46
                        data = {}
                        for k,z,v in zip(ROLES,act,q,strict=True):
                            before = measure(v[:n+1])
                            assert before['adjacent']==ref['turns'][z] and abs(before['ratio']-ref['ratio'][z])<1e-8
                            data[k] = dict(approach=before,extended=measure(v[:m+1]))
                        records.append(dict(game=ref['game'],id=key[0],leg=j,body=i,n=n,m=m,data=data))
            assert not known
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=records,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
