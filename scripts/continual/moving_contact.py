"""CL302. Share CL301's direction controller with the end of a table movement."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import impulse_direction_trials as drop,drive_surface_trials as base,tool_contrast as tool
from .impulse_direction_trials import skill,digest,_read,_write

ROOT = Path('artifacts/cl302_moving_contact')
ROLES = ('all','none','sign','hold','original')
OPTIONS = [(k,s) for k in ROLES for s in (-1,1)]


def setup(player,h):
    # Only the starting movement, handoff time and expected incoming velocity
    # come from CL242. Never use a subsequent control for direction feedback.
    initial = np.r_[h['q'][:5],h['ref'][:5]]
    f = player.observer.predict(*base.motor.cam.features(h["x"]))
    bank = player.params
    path = base.motor.path
    j,goal,clock = path.retrieve(bank,f,initial,'metric')
    move = path.motion(goal,bank['rate'][j],clock,initial[5:],player.limits,46)
    _,v,_ = path.project(f,bank['x'][[j],1])
    return move,int(np.clip(round(clock)-5,1,45)),v[0]


def request(sign,incoming):
    desired = [.6*sign,4.2,1.8]-incoming
    return desired/np.linalg.norm(desired)


def exercise(a,sim,long,body,state,arm,history,prior):
    original,start,velocity = history
    u = np.repeat(original[None],len(OPTIONS),axis=0)
    u[:-2,start:] = 0.
    refs = np.tile(state['ref'][:5],(len(OPTIONS),1))
    stride,lo,hi = body.limits[:,:5]
    for cmd in original[:start]:
        refs = np.clip(refs+cmd*stride,lo,hi)
    def evaluate():
        unique,inv = np.unique(u,axis=0,return_inverse=True)
        q,y = base.timing.native.execute(a,sim,long,body,state,14,unique)
        idx = inv.ravel()
        return q[idx],y,idx
    seen = [[] for _ in OPTIONS]
    for tick in range(start,min(start+10,len(original))):
        # Expensive diagnostic: reconstruct a prefix from its issued rates.
        # Only the pre-command encoder row can cross into the policy.
        q,_,_ = evaluate()
        for i,(k,sign) in enumerate(OPTIONS[:-2]):
            obs = q[i,tick]
            if not np.isfinite(obs).all():
                continue
            goal = request(sign,velocity)
            u[i,tick] = skill.command(arm,obs,refs[i],stride,goal,prior[k])
            seen[i].append([tick,obs.tolist(),refs[i].tolist()])
        refs = np.clip(refs+u[:,tick]*stride,lo,hi)
    q,y,idx = evaluate()
    again,z,jj = evaluate()
    np.testing.assert_array_equal(idx,jj)
    np.testing.assert_array_equal(q,again)
    for key in ('approach','legal','landing'):
        np.testing.assert_array_equal(y[key],z[key])
    labels = tool.half_table.outcome(y['legal'].astype(bool),y['landing'])
    result = []
    for i,(key,sign) in enumerate(OPTIONS):
        for tick,obs,ref in seen[i]:
            np.testing.assert_array_equal(q[i,tick],obs)
            rate = drop.issue(arm,prior[key],stride,request(sign,velocity),(obs,ref))
            np.testing.assert_array_equal(u[i,tick],rate)
        ap = y['approach'][idx[i]]
        result.append(dict(key=key,sign=sign,side=int(labels[idx[i]]),hit=bool(ap[18]==1),
            tick=float(60*ap[0]) if ap[18]==1 else None,readings=seen[i],u=u[i].tolist()))
    return dict(start=start,incoming=velocity.tolist(),trials=result)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),base.motor.BANK,kine.MODEL,drop.optical.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp'),drop.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (base,base.source,base.access,base.motor,base.motor.path,
        base.motor.cam,base.timing,base.timing.native,base.timing.advance,base.timing.advance.a,tool,
        tool.half_table,tool.blade_rotation,t,long,kine,drop,skill))
    data = list(base.source.inputs(files))
    arm,player = kine.Arm(),base.motor.Motor(False)
    angles,_ = drop.learn(arm,slot)
    assert angles==_read(drop.ROOT/'results.json')['practice'][slot]['angles']
    with np.load(drop.optical.DATA) as f:
        assert not set(f['launch'][f['a']==3])&{r['launch'] for _,_,r,_,_ in data}
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,_ = tool.setup(t,core,drop.table.ANGLES[slot]/tool.STEP,files)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for p in range(3):
                for _,s,r,_,_ in [x for x in data if x[0]==p][:4]:
                    base.access.relocate(a,s,body,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    row = exercise(a,sim,long,body,s,arm,setup(player,r['h']),angles)
                    rows.append(dict(**row,launch=r['launch'],panel=p,h=r['h']))
                    print(slot,len(rows),row['start'],flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
