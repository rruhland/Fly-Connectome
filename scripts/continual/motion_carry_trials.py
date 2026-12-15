"""CL217. Native branches for remembered early wrist corrections."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import multiprocessing as mp
import numpy as np
from . import wrist_scale_trials as pilot
from .wrist_scale_trials import prior,data,link,digest,_read,_write

from . import first_motion as motor, scale_memory_trials as archive

ROOT = Path('artifacts/cl217_motion_carry')



def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s
    start = process_time()
    meta = prior.base.ROOT/'cases.json'
    rows = _read(meta)['rows']
    original,_ = data.load('original')
    old = archive.ROOT/f'trials-{slot}.npz'
    assert all(digest(k)==h for k,h in _read(old.with_suffix('.json'))['pins'].items())
    with np.load(old) as z:
        prior_data = dict(z)
    files = {old,old.with_suffix(".json"),Path(motor.__file__),Path(__file__),ROOT/'PROTOCOL.md',meta,prior.ROOT/'original.json',prior.ROOT/'original.npz',
             s.L.DATA,s.W.M.PLAN,pilot.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (link,data,prior,prior.stand,t,t.D,t.A,s,s.L,s.W,s.W.M,s.T,s.K,s.F.E,pilot))
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = prior.stand.setup(t)
    _,_,optics,_ = s.F.E.bank()
    policy = (s,s.models()[0],optics)
    records = []
    groups = prior.groups(t,s,m)
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i in range(slot,len(groups),4):
            if 61<=i<148:
                continue
            r,p,w,c,latch = groups[i]
            assert r['prefix']==rows[i]['prefix']
            tick = w['ticks'][0]
            public,physical,obs = pilot.plan(tick,m.limits,policy,link.ACTIONS)
            np.testing.assert_array_equal(physical[0,0],original['tape'][i])
            cut = prior.stand.relocate(a,c)
            j = len(records)
            assert prior_data['index'][j]==i
            ref = prior_data['ref'][j]
            np.testing.assert_array_equal(public[:,:,:8],prior_data['public'][j])
            tapes = np.empty((3,2,3,32,5))
            for k,gain in enumerate(link.GAINS):
                for start_id in (1,2):
                    for h in range(3):
                        u = motor.join(public[k,start_id],public[k,h],ref[k],m.limits)
                        tape = link.actuate(u,ref[k,4],m.limits,gain)
                        np.testing.assert_array_equal(tape[:motor.START],physical[k,start_id,:motor.START])
                        if h==start_id:
                            np.testing.assert_array_equal(tape,physical[k,h])
                        tapes[k,start_id-1,h] = tape
            y = pilot.evaluate(t,s,a,sim,cut,latch,tapes.reshape(3,6,32,5))['outcome'].reshape(3,2,3,3)
            for h in (1,2):
                np.testing.assert_array_equal(y[:,h-1,h],prior_data['outcome'][j,:,h])
            records.append(dict(index=i,launch=rows[i]['launch'],outcome=y))
    dest = ROOT/f'trials-{slot}.npz'
    np.savez_compressed(dest,limits=m.limits,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    a.close()
    stock.close()
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(records),process_time()-start,flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2052_policy_transfer
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    todo = [(j,cores[j%len(cores)]) for j in range(4) if not (ROOT/f'trials-{j}.json').exists()]
    with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
        pool.starmap(run,todo,chunksize=1)
