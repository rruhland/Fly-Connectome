"""CL272. Timing diagnosis on exact-flight low options. Never used in play."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import miss_practice as previous,body_start as transplant
from .miss_practice import access,stand,drive,teacher,job,cap,capture,old,advance,digest,_read,_write

ROOT = Path('artifacts/cl272_prep_time')
TIMES = (0,12,36,90)


def cases(panel,files):
    path = previous.ROOT/f'trial-{panel}.json'
    files.update([path,path.with_suffix('.npz')])
    assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    with np.load(path.with_suffix('.npz')) as z:
        d = dict(z)
    states = old.cuts(files)
    i = -1
    for idx,(group,_,g) in enumerate(capture.games(files)):
        if group!=panel:
            continue
        for j,p in enumerate(g['points']):
            for k,w in enumerate(p['windows'][1:],1):
                i += 1
                pos = np.flatnonzero(d['index']==i)
                if not len(pos):
                    continue
                r = pos.item()
                if d['later'][r,1]>=1.:
                    continue
                launch = int(d['launch'][r])
                assert (p['card']['id'],k)==(launch,d['leg'][r])
                tick,_ = cap.index(p,k)
                targets = d['target'][r,2].reshape(-1,23)
                valid = np.flatnonzero(np.isfinite(targets[:,0]))
                _,slots = np.unique(targets[valid],axis=0,return_index=True)
                for slot in sorted(valid[slots]):
                    approach = d['approach'][r,2].reshape(-1,19)[slot]
                    assert not approach[18]
                    yield (launch,int(slot)),states[idx,j,k],w['t']-tick,targets[slot],approach


def warmup(a,body,long,guard,phy,s,goal,times=TIMES,hold=False):
    """Store donors before restoring the original ball. Each extra tick is 8 native steps."""
    import mujoco
    transplant.restore(s,a,body,long)
    q,v,c = transplant.axes(a)
    d,m = a.data,a.model
    assert a.motor_envelope and a.velocity_guard and m.na==0
    assert abs(m.opt.timestep-1/480)<1.e-15
    a.ball[:] = [0.,0.,30.]
    a.velocity[:] = 0.
    inc = a._joint_increments[c]
    stride,lo,hi = body.limits
    np.testing.assert_allclose(stride,inc*8)
    nominal = m.actuator_forcerange[c].copy()
    snapshots = {}
    reason = None
    peak = 0.
    for i in range(1,max(times)+1):
        prev = a.joints.copy()
        cmd = np.zeros(6)
        if not hold:
            cmd[:5] = np.clip((goal-d.ctrl[c[:5]])/stride[:5],-.8,.8)
        for sub in range(8):
            d.ctrl[c] = np.clip(d.ctrl[c]+inc*cmd,lo,hi)
            rate = d.qvel[a._near_dofs]/phy.NOMINAL_NO_LOAD
            try:
                m.actuator_forcerange[c] = nominal*np.clip(1+rate[:,None]*[1.,-1.],0.,1.)
                mujoco.mj_step(m,d)
            finally:
                m.actuator_forcerange[c] = nominal
            peak = max(peak,float(np.max(abs(d.qvel[a._near_dofs]))))
            if peak>phy.NOMINAL_NO_LOAD:
                reason = dict(kind='speed',step=8*(i-1)+sub+1)
                break
            faults = guard.violations(d)
            if faults:
                reason = dict(kind='clearance',step=8*(i-1)+sub+1,pair=list(faults[0]))
                break
        if reason:
            break
        if i in times:
            donor = dict(qpos=d.qpos[q].copy(),qvel=d.qvel[v].copy(),warm=d.qacc_warmstart[v].copy(),
                     ref=d.ctrl[c].copy(),prev=prev)
            snapshots[i] = (donor,peak)
    return snapshots,reason


def attempt(t,long,a,body,sim,s,arm,lead,r,goal):
    tape = teacher.job.issue(r[None],arm,lead,s['ref'],body.limits)
    assert np.max(abs(tape))<=.8
    result = job.branch(t,long,a,sim,body,s,lead,tape)
    h = result['approach'][0]
    return dict(q=s['q'][:5].tolist(),ref=s['ref'][:5].tolist(),windup_error=float(max(abs(s['q'][:5]-goal))),
            windup_ref_error=float(max(abs(s['ref'][:5]-goal))),award=result['award'][0].tolist(),
            approach=h.tolist() if np.isfinite(h).all() and h[0]>0. else None)


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (previous,transplant,cap,capture,old,access,stand,drive.T,teacher,
         teacher.job,access.prior.window,advance,advance.a,job,t,t.A,long,phy,cad,kine))
    core = sorted(os.sched_getaffinity(0))[panel]
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for key,s,lead,r,original in cases(panel,files):
            rate = drive.T.drive(arm,r)
            assert 60*r[0]>9.
            goal = np.clip(r[7:12]-6*rate,*body.limits[1:,:5])
            base = attempt(t,long,a,body,sim,s,arm,lead,r,goal)
            np.testing.assert_allclose(base['approach'],original,rtol=0.,atol=1.e-9)
            assert not any(base['award'])
            trials = [base]
            transplant.restore(s,a,body,long)
            ball = np.r_[a.ball,a.velocity,a.spin]
            states,reason = warmup(a,body,long,guard,phy,s,goal)
            for n in TIMES[1:]:
                if n not in states:
                    assert reason
                    trials.append(dict(invalid=reason))
                    continue
                donor,peak = states[n]
                changed = transplant.swap(a,body,long,s,donor)
                np.testing.assert_array_equal(ball,np.r_[a.ball,a.velocity,a.spin])
                if changed is None or guard.violations(a.data):
                    trials.append(dict(invalid=dict(kind='combined')))
                    continue
                row = attempt(t,long,a,body,sim,changed,arm,lead,r,goal)
                trials.append(dict(row,peak=peak))
            rows.append(dict(launch=key[0],slot=key[1],goal=goal.tolist(),target=r.tolist(),trials=trials))
            print(panel,key,[v.get('invalid',{}).get('kind','ok') for v in trials],round(process_time()-start,1),flush=True)
    a.close()
    stock.close()
    _write(ROOT/f'panel-{panel}.json',dict(times=TIMES,rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
