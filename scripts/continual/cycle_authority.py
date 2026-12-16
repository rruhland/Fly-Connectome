"""CL358. Native authority of a single direct joint revision at an advance warning."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import local_effects as old,contact_lead as guard
from .local_effects import source,actor,motor,native,access,LEVELS,half_table,digest,_read,_write

ROOT = Path('artifacts/cl358_cycle_authority')
AXES = np.vstack((np.zeros(5),np.eye(5),-np.eye(5)))
ROLES = ['base']+[f'{s}{j}' for s in ('plus','minus') for j in range(5)]


def warning(arm,shift,history,cue,end):
    for t in range(max(cue,guard.AGE),min(len(history),cue+end)):
        x = history[t-guard.AGE][1]
        if x is None or x[4]>=-.85:
            continue
        prev,current = arm.pose(np.array([history[t-1][2],history[t][2]]))
        prev[:3] += shift
        current[:3] += shift
        z,d = guard.geometry(np.asarray(x),current,prev)
        if guard.alarms(z,d)[0]:
            return dict(t=t-cue,z=z.tolist(),distance=d,x=x,q=history[t][2],ref=history[t][3])
    return None


def actions(player,h,goals,signal):
    q,v,clock = goals[:3]
    u = actor.movement(player,q,v,clock,h['ref'])
    out = np.repeat(u[None],len(AXES),axis=0)
    if signal is None:
        return out
    tick = signal['t']
    stride,lo,hi = player.limits[:,:5]
    ref = np.array(h['ref'][:5])
    for cmd in u[:tick]:
        ref = np.clip(ref+stride*cmd,lo,hi)
    np.testing.assert_allclose(ref,signal['ref'],rtol=0.,atol=1.e-10)
    servo = actor.servo.Servo('fixed',player.limits)
    for j,axis in enumerate(AXES[1:],1):
        out[j,tick] = np.clip(u[tick]+.32*axis,-.8,.8)
        after = np.clip(ref+stride*out[j,tick],lo,hi)
        for t in range(tick+1,min(46,int(np.ceil(clock+2)))):
            out[j,t] = servo.step(None,after,q,v,clock-t)[0]
            after = np.clip(after+stride*out[j,t],lo,hi)
    return out


def issue(arm,shift,player,p,cue,r,h):
    goals = old.requests(player,arm,shift,h,r)
    end = min(46,int(np.ceil(goals[2]+2)))
    alert = warning(arm,shift,p['obs'],cue,end)
    u = actions(player,h,goals,alert)
    if alert is not None:
        t = alert['t']
        np.testing.assert_array_equal(np.asarray(p['actions'][cue:cue+t+1])[:,:5],u[0,:t+1])
    return alert,u


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    path = old.ROOT/f'case-{slot}.json.gz'
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,body.MODEL,old.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp'),path}
    files.update(Path(o.__file__) for o in (old,guard,source,old.forecast,old.probe,actor,actor.table,actor.table.prior,
        actor.control,actor.servo,actor.flight,motor,motor.cam,motor.path,native,native.source,native.old,
        native.advance,native.advance.a,half_table,access,access.stand,t,t.A,long,body,face))
    ref = _read(path)
    assert all(digest(k)==v for k,v in ref['pins'].items())
    arm,player,shift = body.Arm(),motor.Motor(False),old.load_shift()
    a,hand,sim,stock,safety = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for (s,p,cue,j,r,h),original in zip(source.cases(slot,files),ref['rows'],strict=True):
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not safety.violations(a.data,update=False)
                alert,u = issue(arm,shift,player,p,cue,r,h)
                np.testing.assert_array_equal(u[0],original['u'][0])
                assert abs(u).max()<=.8
                unique,inv = np.unique(u,axis=0,return_inverse=True)
                with native.source.surface(a,sim,LEVELS['regular']):
                    out = native.branch(t,long,a,sim,hand,s,14,unique)
                effects = old.measure(out,face)
                values = [effects[k] for k in inv.ravel()]
                old.check(p,j,values[0])
                assert values[0]==original['outcomes'][0]
                rows.append(dict(id=p['card']['id'],leg=j,sign=r['sign'],alert=alert,
                      outcomes=values,u=unique.tolist(),ix=inv.ravel().tolist(),panel=slot//2,
                      branches=len(unique)+2*int(out['award'][:,0].sum())))
                print(slot,len(rows),len(unique),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
