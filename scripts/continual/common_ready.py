"""CL288. A common outbound pose, then a privileged choice at the first inward cue."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import pre_reply as early,notice_trials as notice,recall_motor as motor
from .pre_reply import (cap,capture,old,cue,prior,transplant,job,access,drive,stand,advance,teacher,
                        digest,_write,_read)

ROOT = Path('artifacts/cl288_ready')
READY = np.array([0.,-1.45,-.60,1.45,-.75])


def change(a,body,long,guard,phy,before,end,actions,wait,ready):
    """Play interval through first sight, then recover for ordinary strokes."""
    import mujoco
    transplant.restore(before,a,body,long)
    q,v,c = transplant.axes(a)
    d,m = a.data,a.model
    a.ball[:] = [0.,0.,30.]
    a.velocity[:] = 0.
    inc = a._joint_increments[c]
    nominal = m.actuator_forcerange[c].copy()
    assert 0<wait<=len(actions)
    try:
        for i,u in enumerate(actions):
            prev = a.joints.copy()
            if ready or i>=wait:
                goal = READY if i<wait else end['ref'][:5]
                u = np.r_[np.clip((goal-d.ctrl[c[:5]])/body.limits[0,:5],-.8,.8),0.]
            for _ in range(8):
                d.ctrl[c] = np.clip(d.ctrl[c]+inc*u,*body.limits[1:])
                rate = d.qvel[a._near_dofs]/phy.NOMINAL_NO_LOAD
                m.actuator_forcerange[c] = nominal*np.clip(1+rate[:,None]*[1.,-1.],0.,1.)
                mujoco.mj_step(m,d)
                if max(abs(d.qvel[a._near_dofs]))>phy.NOMINAL_NO_LOAD:
                    return None,'speed'
                if guard.violations(d):
                    return None,'clearance'
    finally:
        m.actuator_forcerange[c] = nominal
    donor = dict(qpos=d.qpos[q],qvel=d.qvel[v],warm=d.qacc_warmstart[v],ref=d.ctrl[c],prev=prev)
    s = transplant.swap(a,body,long,end,donor)
    if s is None or guard.violations(d):
        return None,'combined'
    return s,None


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (early,early.record,notice,prior,prior.previous,cue,transplant,cap,capture,
           old,access,stand,drive.T,teacher,teacher.job,access.prior.window,advance,advance.a,job,t,t.A,long,phy,cad,
           kine,motor,motor.prior,motor.cam,motor.path))
    core = sorted(os.sched_getaffinity(0))[panel]
    pending = notice.simulation_inputs(panel,t,long,files,core)
    low = {r['launch']:(s,np.stack([x[1] for x in options])) for r,_,s,options in pending}
    a,body,sim,scene,guard = access.setup(t,core,np.zeros(3))
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    player = motor.Motor(False)
    cuts,normal = early.cuts(files),old.cuts(files)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p in cue.arrivals(files):
            if r['panel']!=panel:
                continue
            ix = r['game'],r['point'],r['leg']
            before = cuts[ix+(0,)]
            s = normal[ix]
            tick = int(before['tick'])
            first = r['first']
            end = first if r['low'] else r['normal']
            acts = np.array(p['actions'][tick:end])
            snap = low[r['launch']][0] if r['low'] else s
            err = early.check(a,body,long,phy,before,snap,acts)
            h = cap.index(p,r['leg'])[1]
            lead = r['onset']-end
            trials = {}
            for role in ('stock','wait','ready'):
                state,reason = (s,None) if role=='stock' else change(
                         a,body,long,guard,phy,before,snap,acts,first-tick,role=='ready')
                if reason:
                    trials[role] = dict(invalid=reason,won=False,stable=False,hit=False)
                    continue
                if r['low'] and role!='stock':
                    targets = low[r['launch']][1].copy()
                    targets[:,0] += (r['normal']-first)/60
                    u = teacher.job.issue(targets,arm,lead,state['ref'],body.limits)
                    n = lead
                else:
                    n = r['onset']-r['normal']
                    u = player.choose(h['x'],state['q'],state['ref'])[0][None,:n+32]
                assert u.shape[1:]==(n+32,5) and abs(u).max()<=.8
                result = job.branch(t,long,a,sim,body,state,n,u)
                won = result['award'][:,0]
                stable = result['award'].all(1)
                trials[role] = dict(won=bool(won.any()),stable=bool(stable.any()),
                          hit=bool((result['approach'][:,18]==1).any()),choices=len(u),
                          awards=result['award'].tolist(),ref=state['ref'][:5].tolist())
            assert trials['stock']['won']==r['legal']
            if r['low']:
                assert not trials['wait']['won']
            rows.append(dict(index=ix,launch=r['launch'],low=r['low'],wait=first-tick,recover=end-first,
                             error=err,trials=trials))
            print(panel,len(rows),r['launch'],r['low'],[v['won'] for v in trials.values()],flush=True)
    a.close()
    scene.close()
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
