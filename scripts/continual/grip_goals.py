"""CL131. Recover chosen-half scoreboard labels on matched changes of grip."""
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import roll_scale as old, half_table as referee
from .roll_scale import digest,_read,_write,b,TWIST,ACTIONS

ROOT = Path('artifacts/cl131_grip_goals')
PLAN = ROOT/'PROTOCOL.md'


def run(slot,core):
    import mujoco as mj
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt19_so101 as body,tt1064_clear_grasp as grasp
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    src = old.ROOT/f'trials-{slot}.json'
    assert all(digest(k)==v for k,v in _read(src)['pins'].items())
    files = {PLAN,Path(__file__),src,F.BANK}
    files.update(Path(o.__file__) for o in (old,referee,b,b.stand,body,grasp,t.D,t.A,s.L,F,F.W.M,F.Q.K,F.Q.L,F.Q.T,long))
    with np.load(src.with_suffix('.npz')) as f,np.load(F.BANK) as h:
        earlier,bank = dict(f),dict(h)
    step = int(TWIST[slot])
    setup = t.L.setup
    with (grasp.longer_neck(),patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+.06*step),
          patch.object(t.L,'setup',lambda _:setup(core))):
        a,m,sim,stock = b.stand.setup(t)
    assert old.check(a.model,step)==old.check(sim.model,step)
    guard = ArmClearance(a.model)
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for n,(i,launch,w,c,latch) in enumerate(old.cases(s,m,a,long,files)):
            assert (i,launch)==(earlier['index'][n],earlier['launch'][n])
            tick = {k:np.asarray(v) for k,v in w['ticks'][0].items()}
            u = old.motions(F,bank,tick,m.limits)
            np.testing.assert_array_equal(u,earlier['u'][n])
            c.restore(a)
            mj.mj_forward(a.model,a.data)
            valid = not guard.violations(a.data,update=False)
            assert valid==earlier['valid'][n]
            sides = np.zeros((3,len(u)),int)
            tested = np.zeros_like(sides,bool)
            if valid:
                for j,dz in enumerate((0.,-.001,.001)):
                    take = np.ones(len(u),bool) if not dz else sides[0]!=0
                    if not take.any():
                        break
                    cut = t.A.shifted(a,c,dz) if dz else c
                    out = t.D.score(a,sim,cut,latch,u[take])
                    sides[j,take] = referee.outcome(out['legal'].astype(bool),out['landing'])
                    tested[j,take] = True
            np.testing.assert_array_equal(sides[0]!=0,earlier['win'][n])
            np.testing.assert_array_equal(sides[1:].T!=0,earlier['stress'][n])
            records.append(dict(onset=tick['x'],index=i,launch=launch,sides=sides,valid=valid,tested=tested))
    assert len(records)==96
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,step=step,
        pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in files}))
    print(slot,len(records),process_time()-start,flush=True)
    a.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2054_live_policy,tt1432_long_cut,tt1064_clear_grasp
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    todo = [(j,cores[j%len(cores)]) for j in (4,0,1,2,3) if not (ROOT/f'trial-{j}.json').exists()]
    with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
        pool.starmap(run,todo,chunksize=1)
