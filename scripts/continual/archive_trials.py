"""CL350. Change only the correction read from the earlier optical history."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import error_archive as memory,center_play as center,joint_trials as source
from .error_archive import ROOT,NAMES,digest,_read,_write
from .joint_trials import native,access,half_table
from .center_play import motor


def commands(player,arm,shift,h,sign,estimates):
    f,d = memory.surface.forecast(player,h)
    out = []
    for name in NAMES:
        theta = np.asarray(estimates[name])
        y = f+d@theta
        q,v,t = motor.actor.request(player,arm,h,f,y,theta,'empirical',sign)
        delta = motor.change(arm,shift,y,q,v,t,player.limits,sign)[-1]
        out.append(motor.actor.movement(player,q+delta[:5],v,t+delta[5],h['ref']))
    return np.stack(out)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[-1]
    os.sched_setaffinity(0,{core})
    start = process_time()
    assert slot==0
    forecast = ROOT/'results.json'
    files = {Path(__file__),forecast,body.MODEL,memory.motor.BANK,motor.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(k.__file__) for k in (source,source.live,memory,center,motor,motor.job,motor.actor,
        motor.actor.servo,motor.actor.control,motor.actor.flight,motor.forecast,memory.motor.path,
        access,access.stand,native,native.source,native.old,native.advance,native.advance.a,half_table,t,t.A,long,body))
    sessions = _read(forecast)
    assert sessions['passed'] and all(digest(k)==v for k,v in sessions['pins'].items())
    examples = memory.inputs(files)
    states = {r['launch']:s for panel,s,r,_,tracks in source.inputs(files)}
    assert len(states)==len(examples)==28
    arm,player,shift = body.Arm(),memory.motor.Motor(False),motor.job.load_shift()
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,(launch,h,labels) in enumerate(examples):
                s = states[launch]
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                np.testing.assert_allclose(np.r_[s['q'],s['ref']],np.r_[h['q'],h['ref']],rtol=0.,atol=1.e-10)
                for order,session in enumerate(sessions['sessions']):
                    r = session[i]
                    assert r['launch']==launch and labels[r['level']][0]==r['tick']
                    u = commands(player,arm,shift,h,r['sign'],r['theta'])
                    assert np.max(abs(u))<=.8
                    unique,ix = np.unique(u,axis=0,return_inverse=True)
                    ix = ix.ravel()
                    with native.source.surface(a,sim,r['level']):
                        out = native.branch(t,long,a,sim,hand,s,14,unique)
                    y = out['award']
                    hit = out['approach'][:,18]==1
                    margin = 60*out['approach'][hit,0]-r['tick']
                    assert np.all(margin>0)
                    side = half_table.outcome(y[:,0],out['landing'])
                    rows.append(dict(order=order,launch=launch,i=i,unique=unique.tolist(),ix=ix.tolist(),
                          sides=side[ix].tolist(),hit=hit[ix].tolist(),stable=y[ix].all(1).tolist(),
                          margin=float(np.min(margin)) if len(margin) else None,
                          branches=len(unique)+2*int(y[:,0].sum())))
                print(i,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/'physical.json.gz',dict(cpu=process_time()-start,rows=rows,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
