"""CL094. Compare the same game onsets at a fixed lower base, then check reach."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import numpy as np
from . import low_face as h
from .low_face import a,source,_read,_write,digest

ROOT = Path('artifacts/cl094_lower_base')
PLAN = ROOT/'PROTOCOL.md'
SHIFT = np.array([0.,0.,-.06])
BELOW = (1,2,7,19,30,36)
b = a.early.b


def alternatives(arm,path,initial,limits,original,world,guard,ref):
    moves,proposals = [],[]
    for mode in h.BANDS[1:]:
        for option in h.solve(arm,path,initial,limits,original,mode):
            t = option[0]
            check = a.T.u.static(world,guard,t[7:12],t[12:15],t[15:18])
            include = bool(t[18]<=.076 and check[0]>=-.003)
            proposals.append(dict(target=t.tolist(),mode=mode,check=list(map(float,check)),include=include))
            if include:
                moves.append(h.actions(arm,limits,ref,option))
    return moves,proposals


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long,tt37_opponent as live
    from scripts.experimental import tt2054_live_policy as player,tt1065_rotary_transfer as body
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    raw,_,_ = source.load()
    cases = {tuple(raw['index'][j]):(n,j) for n,j in enumerate(np.flatnonzero(raw['original']))}
    files = {PLAN,Path(__file__),player.BANK,source.ROOT/'results.json',h.ROOT/'results.json',body.MODEL}
    files.update(Path(o.__file__) for o in (a,a.T,a.T.u,player,source,h,long,s.C,s.A,b,b.stand,b.cap.live))
    setup = s.L.setup
    with a.cap.scene(panel,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        base,m,old,_ = b.stand.setup(s)
        with patch.object(b.cap.live,'DELTA',b.stand.DELTA+SHIFT),b.cap.live.arena_context():
            world = live.arena()
        sim = s.L.P.cache._env(world).engine.predict
    twist = a.cap.PANEL[panel].ANGLES[slot]
    for model in (base.model,old.model,world.model,sim.model):
        a.cap.fixed.base.old.base.check(model,twist/.06)
    assert world.model.geom('cl026_support').id in sim.second
    guard = ArmClearance(world.model)
    arm = body.Arm()
    a.adapt(arm,twist)
    arm.coef[:3,0] += SHIFT
    with np.load(player.BANK) as f:
        motor = dict(f)
    records = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]):
        for key,p,w,c,latch,amount in a.records(panel,slot,m,long,files):
            n,j = cases[tuple(key)]
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            u = a.cap.fixed.base.motion(player,tick,m.limits,motor,amount)
            with s.L.P.T.course(base):
                original = a.measure(s,base,old,c,latch,u[None])
            np.testing.assert_array_equal(original['survived'][0],raw['survived'][j])
            np.testing.assert_allclose(original['approach'][0],raw['approach'][j],atol=1.e-10,rtol=0.)
            cut = b.translate(base,world,c,SHIFT)
            for camera in ('eye_left','eye_right','tt19_left','tt19_right'):
                np.testing.assert_array_equal(base.data.camera(camera).xpos,world.data.camera(camera).xpos)
                np.testing.assert_array_equal(base.data.camera(camera).xmat,world.data.camera(camera).xmat)
            failures = guard.violations(world.data,update=False)
            record = dict(case=n,violations=str(failures) if failures else None,
                          original_ticks=int(original['tested'].sum()),proposals=[])
            records.append(record)
            if failures:
                print('clearance',n,failures,flush=True)
                continue
            moves = [u[None]]
            if n in BELOW:
                path = h.ROOT/f'case-{n}.npz'
                files.add(path)
                with np.load(path) as f:
                    np.testing.assert_array_equal(f['key'],key)
                    opts,desc = alternatives(arm,f['path'],tick['q'][:5],m.limits,raw['approach'][j],
                                             world,guard,tick['ref'])
                moves.extend(opts)
                record['proposals'] = desc
            commands = np.vstack(moves)
            assert abs(commands).max()<=.8
            with s.L.P.T.course(world):
                out = a.measure(s,world,sim,cut,latch,commands)
            dest = ROOT/f'case-{n}.npz'
            np.savez_compressed(dest,key=key,commands=commands,**out)
            files.add(dest)
            print(n,len(commands),int(out['survived'][0,4]),int(out['survived'].all(1).sum()),flush=True)
    _write(ROOT/f'job-{panel}-{slot}.json',dict(cpu=process_time()-start,rows=records,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()
    base.close()


def batch():
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2054_live_policy,tt1432_long_cut
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    jobs = [(p,k) for p in range(2) for k in range(4)]
    todo = [(p,k,cores[i%len(cores)]) for i,(p,k) in enumerate(jobs)
            if not (ROOT/f'job-{p}-{k}.json').exists()]
    if todo:
        with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
            pool.starmap(run,todo,chunksize=1)


if __name__=='__main__':
    batch()
