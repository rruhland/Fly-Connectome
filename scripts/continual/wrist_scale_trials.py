"""CL208. Is there any reason to infer the external wrist calibration?"""
import sys
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import payload as prior,payload_score as data,wrist_scale as link
from .live_score import digest,_read,_write

ROOT = Path('artifacts/cl208_wrist_scale')
DATA = ROOT/'trials.npz'


def sample(rows):
    launches = {}
    for i in range(61,148):
        launches.setdefault(rows[i]['launch'],i)
    assert set(launches).isdisjoint(r['launch'] for r in rows[:61]+rows[148:])
    return list(launches.values())[:24]


def plan(tick,limits,policy,actions):
    public,physical,observed = [],[],[]
    for gain in link.GAINS:
        t = link.sense(tick,gain)
        np.testing.assert_allclose(link.convert(t['ref'][4],gain),tick['ref'][4],atol=1.e-12)
        u = np.stack([link.motor(*policy,limits,t,*choice) for choice in actions])
        v = np.stack([link.actuate(m,t['ref'][4],limits,gain) for m in u])
        public.append(u)
        physical.append(v)
        observed.append([t['q'][4],t['ref'][4]])
    return np.stack(public),np.stack(physical),np.array(observed)


def evaluate(t,s,a,sim,c,latch,commands):
    shape = commands.shape[:2]
    u = commands.reshape(-1,32,5)
    out = t.D.score(a,sim,c,latch,u)
    y = np.zeros((len(u),3),bool)
    y[:,0] = out['legal']
    for j,dz in enumerate((-.001,.001),1):
        if y[:,0].any():
            cut = t.A.shifted(a,c,dz)
            y[y[:,0],j] = t.D.score(a,sim,cut,latch,u[y[:,0]])['legal']
    return dict(outcome=y.reshape(*shape,3),hit=(out['approach'][:,18]==1).reshape(shape))


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s
    start = process_time()
    meta = prior.base.ROOT/'cases.json'
    rows = _read(meta)['rows']
    take = sample(rows)
    original,_ = data.load('original')
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta,prior.ROOT/'original.json',prior.ROOT/'original.npz',
             s.L.DATA,s.W.M.PLAN}
    files.update(Path(m.__file__) for m in (link,data,prior,prior.stand,t,t.D,t.A,s,s.L,s.W,s.W.M,s.T,s.K,s.F.E))
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = prior.stand.setup(t)
    _,_,optics,_ = s.F.E.bank()
    policy = (s,s.models()[0],optics)
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,(r,p,w,c,latch) in enumerate(s.samples(m),61):
            if i not in take:
                continue
            assert r['prefix']==rows[i]['prefix']
            public,physical,obs = plan(w['ticks'][0],m.limits,policy,link.ACTIONS)
            np.testing.assert_array_equal(physical[0,0],original['tape'][i])
            cut = prior.stand.relocate(a,c)
            measured = evaluate(t,s,a,sim,cut,latch,physical)
            np.testing.assert_array_equal(measured['outcome'][0,0],
                                          np.r_[original['win'][i,1],original['stress'][i,1]])
            records.append(dict(index=i,launch=rows[i]['launch'],observed=obs,
                                public=public,physical=physical,**measured))
            if len(records)==len(take):
                break
    assert len(records)==24
    np.savez_compressed(DATA,limits=m.limits,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    a.close()
    stock.close()
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
