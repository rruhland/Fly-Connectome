"""CL274. Hold the opponent response constant during pre-reply motion."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import pre_reply_capture as record,low_notice as cue,prep_time as prior
from .pre_reply_capture import ROOT,cap,capture,digest,_read,_write
from .prep_time import transplant,old,job,teacher,access,drive,advance,stand

ROLES = ('original','receipt','outgoing','common','reverse')


def cuts(files):
    result = {}
    for i in range(4):
        meta = ROOT/f'cuts-{i}.json'
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        files.update((meta,meta.with_suffix('.npz')))
        with np.load(meta.with_suffix('.npz')) as z:
            d = dict(z)
        for j,k in enumerate(d['index']):
            result[tuple(k)] = {name:a[j] for name,a in d.items()}
    assert len(result)==170
    return result


def shared(limits,reverse=False):
    direction = np.array([-1,1,1,-1,1]) if reverse else np.ones(5)
    return np.where(direction>0,limits[2,:5],limits[1,:5])


def check(a,body,long,phy,start,end,actions):
    """Reconstitute the original arm over this interval without the ball."""
    import mujoco
    transplant.restore(start,a,body,long)
    q,v,c = transplant.axes(a)
    d,m = a.data,a.model
    a.ball[:] = [0.,0.,30.]
    a.velocity[:] = 0.
    inc = a._joint_increments[c]
    nominal = m.actuator_forcerange[c].copy()
    try:
        for u in actions:
            for _ in range(8):
                d.ctrl[c] = np.clip(d.ctrl[c]+inc*u,*body.limits[1:])
                rate = d.qvel[a._near_dofs]/phy.NOMINAL_NO_LOAD
                m.actuator_forcerange[c] = nominal*np.clip(1+rate[:,None]*[1.,-1.],0.,1.)
                mujoco.mj_step(m,d)
    finally:
        m.actuator_forcerange[c] = nominal
    seen = np.r_[d.qpos[q],d.qvel[v],d.ctrl[c]]
    transplant.restore(end,a,body,long)
    want = np.r_[d.qpos[q],d.qvel[v],d.ctrl[c]]
    np.testing.assert_allclose(seen,want,atol=1.e-8,rtol=0.)
    return float(max(abs(seen-want)))


def prep(a,body,long,guard,phy,before,normal,ticks,goal):
    states,reason = prior.warmup(a,body,long,guard,phy,before,goal,times=(ticks,))
    if reason:
        return None,reason
    donor,_ = states[ticks]
    changed = transplant.swap(a,body,long,normal,donor)
    if changed is None or guard.violations(a.data):
        return None,dict(kind='combined')
    return changed,None


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (prior,prior.previous,record,cue,transplant,cap,capture,old,access,stand,
                       drive.T,teacher,teacher.job,access.prior.window,advance,advance.a,job,t,t.A,long,phy,cad,kine))
    core = sorted(os.sched_getaffinity(0))[panel]
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    rows,checks = [],[]
    early,normal = cuts(files),old.cuts(files)
    lows = {}
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p in cue.arrivals(files):
            if r['panel']!=panel:
                continue
            ix = r['game'],r['point'],r['leg']
            pair = [early[ix+(b,)] for b in range(2)]
            errors = []
            for tick,s in zip(record.schedule(p,r['leg']),pair,strict=True):
                assert s['tick']==tick
                err = check(a,body,long,phy,s,normal[ix],np.asarray(p['actions'][tick:r['normal']]))
                errors.append(err)
            checks.append(dict(index=ix,errors=errors))
            if r['low']:
                assert r['launch'] not in lows
                lows[r['launch']] = r,pair
        for (launch,slot),s,lead,r,original in prior.cases(panel,files):
            info,pair = lows[launch]
            goal = np.clip(r[7:12]-6*drive.T.drive(arm,r),*body.limits[1:,:5])
            base = prior.attempt(t,long,a,body,sim,s,arm,lead,r,goal)
            np.testing.assert_allclose(base['approach'],original,rtol=0.,atol=1.e-9)
            assert not any(base['award'])
            trials = [base]
            for role in ROLES[1:]:
                before = pair[int(role!='outgoing')]
                n = info['normal']-int(before['tick'])
                target = shared(body.limits,role=='reverse') if role in ('common','reverse') else goal
                changed,reason = prep(a,body,long,guard,phy,before,s,n,target)
                if reason:
                    trials.append(dict(ticks=n,invalid=reason))
                else:
                    trials.append(dict(prior.attempt(t,long,a,body,sim,changed,arm,lead,r,goal),ticks=n))
            rows.append(dict(launch=launch,slot=slot,trials=trials))
            print(panel,launch,slot,[v.get('award',[None])[0] for v in trials],flush=True)
    a.close()
    stock.close()
    _write(ROOT/f'panel-{panel}.json',dict(roles=ROLES,checks=checks,rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
