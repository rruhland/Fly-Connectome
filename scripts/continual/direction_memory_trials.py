"""CL394. Counterfactual continuations after a common observed movement."""
from pathlib import Path
from time import process_time,perf_counter_ns
import sys
import os
import numpy as np
from . import direction_memory as skill,joint_coupling_trials as job
from .joint_coupling_trials import base,access,timing,motor,learner,digest,_read,_write

ROOT = Path('artifacts/cl394_direction_memory')
ROLES = skill.ROLES


def load(slot,files):
    d,_ = job.practice.load(files)
    body = skill.model.fit(d['q'][:,0],d['ref'])[0]
    path = job.ROOT/f'case-{slot}.json.gz'
    files.add(path)
    prior = _read(path)
    assert all(digest(k)==v for k,v in prior['pins'].items())
    assert {r['launch'] for r in prior['rows']}.isdisjoint(d['launch'])
    return body,prior['rows']


def predict(body,limits,goal,ref,prefix,q,stores,truth):
    commands,maps,ns = [],[],[]
    for k in ROLES:
        start = perf_counter_ns()
        lesson = skill.sense(body,limits,ref,prefix,q,k=='simple')
        matrix = truth if k=='exact' else stores[k].read(lesson,k)
        u = skill.revise(limits,ref,goal,prefix,matrix)
        ns.append(perf_counter_ns()-start)
        maps.append(matrix)
        commands.append(u)
    return np.stack(commands),np.stack(maps),ns


def commit(stores,lesson,simple,won):
    for k,win in zip(ROLES,won,strict=True):
        if k in ('exact','empty','current') or (k=='wins' and not win) or (k=='faults' and win):
            continue
        stores[k].write(simple if k=='simple' else lesson)


def run(slot):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,body.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (job,skill,skill.model,skill.model.forward,learner,learner.prior,
        learner.prior.servo,learner.sensor,job.practice,base,base.source,base.source.job,access,access.stand,
        timing,timing.native,timing.advance,timing.advance.a,t,t.A,long,body,motor,motor.cam,motor.path))
    dynamics,old = load(slot,files)
    player,arm = motor.Motor(False),body.Arm()
    cases = list(base.source.inputs(files))
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    true = job.interface((0,1,-1)[slot])
    f = learner.ROLES.index('frozen')
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for panel in range(3):
                stores = {k:skill.Store() for k in ROLES}
                for n,(s,r) in enumerate((s,r) for g,s,r,_,_ in cases if g==panel):
                    v = old[len(rows)]
                    assert (v['launch'],v['h'],v['panel'],v['n'])==(r['launch'],r['h'],panel,n)
                    goal = learner.target(player,arm,r['h'],(-1,1)[n%2])
                    ref = np.array(r['h']['ref'][:5])
                    prefix = learner.issue(hand.limits,ref,goal,skill.I)[:skill.CUT]
                    enc = np.array(v['enc'][f][:skill.CUT+1])
                    u,maps,ns = predict(dynamics,hand.limits,goal,ref,prefix,enc,stores,true)
                    np.testing.assert_array_equal(u[0],v['issued'][f])
                    access.relocate(a,s,hand,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    moves,idx = np.unique(np.clip(u@true.T,-.8,.8),axis=0,return_inverse=True)
                    idx = idx.ravel()
                    q,approach,y = timing.evaluate(t,long,a,sim,hand,s,14,moves,1.)
                    hit = approach[:,18]==1
                    assert np.all(60*approach[hit,0]>skill.CUT)
                    np.testing.assert_array_equal(learner.sensor.encoder(q[:,:skill.CUT+1]),np.tile(enc,(len(q),1,1)))
                    np.testing.assert_array_equal(y[idx[0]],v['award'][f])
                    lessons = [skill.sense(dynamics,hand.limits,ref,prefix,enc,k) for k in (False,True)]
                    commit(stores,*lessons,y[idx,0])
                    rows.append(dict(launch=v['launch'],n=n,panel=panel,issued=u.tolist(),maps=maps.tolist(),
                          award=y[idx].tolist(),hit=hit[idx].tolist(),ns=ns,branches=len(moves)+2*int(y[:,0].sum())))
                print(slot,panel,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
