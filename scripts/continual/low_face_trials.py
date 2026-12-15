"""CL093. Test the proposed contacts under the actual switched grip dynamics."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import numpy as np
from . import low_face as h
from .low_face import a,source,PLAN,ROOT,_read,_write,digest


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt2362_face_access as g,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as player
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    raw,_,_ = source.load()
    chosen = h.cases(raw)
    files = {PLAN,Path(__file__),player.BANK,source.ROOT/'results.json',g.L.S.body.MODEL}
    files.update(Path(o.__file__) for o in (a,a.T,a.T.u,g,g.L.B.H.native,player,source,h,long,s.C,s.A))
    setup = s.L.setup
    with a.cap.scene(panel,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        world,m,sim,stock = a.early.b.stand.setup(s)
    twist = a.cap.PANEL[panel].ANGLES[slot]
    for model in (world.model,sim.model):
        a.cap.fixed.base.old.base.check(model,twist/.06)
    guard = ArmClearance(world.model)
    flight = g.L.B.H.native.NativeBallFlight(world)
    arm = g.L.S.body.Arm()
    a.adapt(arm,twist)
    with np.load(player.BANK) as f:
        motor = dict(f)
    summaries = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for key,p,w,cut,latch,amount in a.records(panel,slot,m,long,files):
            if tuple(key) not in chosen:
                continue
            n,j = chosen[tuple(key)]
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            old = a.cap.fixed.base.motion(player,tick,m.limits,motor,amount)
            path = g.path(flight,dict(leg=key[-1]),p,w)
            assert np.all(np.diff(path[:,0])>0)
            q = tick['q'][:5]
            cut.restore(world)
            trials = [old[None]]
            proposals = []
            for mode in h.BANDS:
                for option in h.solve(arm,path,q,m.limits,raw['approach'][j],mode):
                    t = option[0]
                    check = a.T.u.static(world,guard,t[7:12],t[12:15],t[15:18])
                    test = mode!='geometry' and t[18]<=.076 and check[0]>=-.003
                    proposals.append(dict(mode=mode,target=t.tolist(),check=list(map(float,check)),
                                         offset=sum(map(len,trials)) if test else None))
                    if test:
                        trials.append(h.actions(arm,m.limits,tick['ref'],option))
            if n==19:
                hit = np.flatnonzero((raw['index']==key).all(1)&~raw['original']&raw['survived'].all(1))[0]
                trials.append(a.commands(tick,m.limits,arm,raw['target'][hit:hit+1])[1])
            u = np.vstack(trials)
            assert abs(u).max()<=.8
            d = a.measure(s,world,sim,cut,latch,u)
            np.testing.assert_array_equal(d['survived'][0],raw['survived'][j])
            np.testing.assert_allclose(d['approach'][0],raw['approach'][j],atol=1.e-10,rtol=0.)
            if n==19:
                assert d['survived'][-1].all()
            pathfile = ROOT/f'case-{n}.npz'
            np.savez_compressed(pathfile,key=key,path=path,commands=u,**d)
            files.add(pathfile)
            summaries.append(dict(case=n,proposals=proposals))
            print(n,len(u),d['survived'][:,4].sum(),round(process_time()-start,2),flush=True)
    _write(ROOT/f'job-{panel}-{slot}.json',dict(cpu=process_time()-start,rows=summaries,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()


def batch():
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2054_live_policy,tt1432_long_cut,tt2362_face_access
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    jobs = sorted(set(k[:2] for k in h.cases(source.load()[0])))
    todo = [(int(p),int(k),cores[i%len(cores)]) for i,(p,k) in enumerate(jobs)
            if not (ROOT/f'job-{p}-{k}.json').exists()]
    if todo:
        with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
            pool.starmap(run,todo,chunksize=1)


if __name__=='__main__':
    batch()
