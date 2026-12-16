"""CL324. Evaluation-only hidden interface between player and native arm."""
from pathlib import Path
from time import process_time,perf_counter_ns
import sys
import os
import numpy as np
from . import joint_coupling as learner, drive_observer_score as practice,drive_surface_trials as base
from .drive_surface_trials import motor,access,timing,digest,_read,_write

ROOT = Path('artifacts/cl324_joint_coupling')


def interface(sign):
    m = np.eye(5)
    for (i,j),angle in zip(((0,4),(1,3)),(.32*sign,-.32*sign)):
        m[i,i] = m[j,j] = np.cos(angle)
        m[j,i] = np.sin(angle)
        m[i,j] = -m[j,i]
    return m


def training(files):
    d,_ = practice.load(files)
    return learner.fit(d['q'][:,0],d['ref']),set(d['launch'])


def role_commands(banks,limits,initial,target,true):
    estimates = np.stack([true if k=='supplied' else bank.read() for k,bank in banks.items()])
    u = np.stack([learner.issue(limits,initial,target,w) for w in estimates])
    return u,estimates


def run(slot):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    p = learner.prior
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,bodymap.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (learner,p,p.table,p.table.prior,p.servo,p.flight,learner.sensor,
        practice,practice.practice,base,base.source,base.source.job,base.source.repeat,access,access.stand,
        motor,motor.cam,motor.path,motor.prior,timing,timing.native,timing.advance,timing.advance.a,t,t.A,long,bodymap))
    lag,seen = training(files)
    player,arm = motor.Motor(False),bodymap.Arm()
    cases = list(base.source.inputs(files))
    assert len({r['launch'] for _,_,r,_,_ in cases}-seen)==len(cases)==40
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    np.testing.assert_array_equal(body.limits,player.limits)
    sign = (0,1,-1)[slot]
    true = interface(sign)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for panel in range(3):
                banks = {k:learner.Map(k,lag) for k in learner.ROLES}
                group = [(s,r) for g,s,r,_,_ in cases if g==panel]
                for n,(s,r) in enumerate(group):
                    h = r['h']
                    target = learner.target(player,arm,h,(-1,1)[n%2])
                    initial = np.asarray(h['ref'][:5])
                    u,m = role_commands(banks,body.limits,initial,target,true)
                    delivered = np.clip(u@true.T,-.8,.8)
                    assert abs(u).max()<=.8
                    access.relocate(a,s,body,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    moves,idx = np.unique(delivered,axis=0,return_inverse=True)
                    idx = idx.ravel()
                    q,approach,y = timing.evaluate(t,long,a,sim,body,s,14,moves,1.)
                    hit = approach[:,18]==1
                    assert np.isfinite(q).all() and all(60*approach[hit,0]>learner.WINDOW)
                    enc = learner.sensor.encoder(q[idx])
                    ts = []
                    for i,b in enumerate(banks.values()):
                        begin = perf_counter_ns()
                        b.update(enc[i],initial,u[i],body.limits)
                        ts.append(perf_counter_ns()-begin)
                    rows.append(dict(panel=panel,n=n,launch=r['launch'],h=h,enc=enc.tolist(),maps=m.tolist(),
                                     issued=u.tolist(),award=y[idx].tolist(),hit=hit[idx].tolist(),ns=ts,
                                     branches=len(moves)+2*int(y[:,0].sum())))
                print(slot,panel,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,sign=sign,cpu=process_time()-start,
       pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
