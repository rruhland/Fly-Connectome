"""Native evaluator. Only causal observations reach the terminal readout."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import moving_contact as m,steering_time as policy,flight_goals_score as flight
from .moving_contact import base,skill,drop,tool,digest,_read,_write
from .steering_time import OPTIONS

ROOT = Path('artifacts/cl305_steering_time')


def compare(a,body,sim,guard,t,long,s,h,old,offset,targets,arm,player):
    source = m.setup(player,h)
    orig,start,vin = source
    controls,goals = policy.alternatives(arm,player,h,offset,targets,source)
    n = len(policy.GOALS)*2
    u = controls[:n]
    stride,lo,hi = body.limits[:,:5]
    refs = np.tile(s['ref'][:5],(n,1))
    for cmd in orig[:start]:
        refs = np.clip(refs+cmd*stride,lo,hi)
    hist = [[] for _ in OPTIONS]
    for tick in range(start,min(start+10,len(orig))):
        q,_ = base.timing.native.execute(a,sim,long,body,s,14,u)
        for i in range(n):
            obs = q[i,tick]
            if np.isfinite(obs).all():
                u[i,tick] = skill.command(arm,obs,refs[i],stride,goals[i],offset)
                hist[i].append([tick,obs.tolist(),refs[i].tolist()])
        refs = np.clip(refs+u[:,tick]*stride,lo,hi)
    for i in range(2):
        np.testing.assert_array_equal(u[i],old['trials'][i]['u'])
    unique,inv = np.unique(controls,axis=0,return_inverse=True)
    inv = inv.ravel()
    main = tool.grade(t,long,a,body,sim,guard,s,14,unique,False)
    assert main['valid']
    q,z = base.timing.native.execute(a,sim,long,body,s,14,unique)
    np.testing.assert_array_equal(main['approach'],z['approach'])
    sides = [main['award']]
    for dz in (-.001,.001):
        args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
        c = long.P.cache._Cut(s['state'],bool(s['received']),args)
        shifted = t.A.shifted(a,c,dz)
        _,y = base.timing.native.execute(a,sim,long,body,dict(s,state=shifted.state),14,unique)
        sides.append(tool.half_table.outcome(y['legal'].astype(bool),y['landing']))
    trials = []
    for i,(key,sign) in enumerate(OPTIONS):
        j = inv[i]
        for tick,obs,ref in hist[i]:
            np.testing.assert_array_equal(q[j,tick],obs)
        ap = z['approach'][j]
        trials.append(dict(key=key,sign=sign,sides=[int(v[j]) for v in sides],
            hit=bool(ap[18]==1),u=controls[i].tolist(),history=hist[i]))
    for i in (0,1,-2,-1):
        assert trials[i]['sides'][0]==old['trials'][i]['side']
    return dict(launch=old['launch'],panel=old['panel'],trials=trials,start=start,branches=len(unique)*3)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    start = process_time()
    ref = m.ROOT/f'case-{slot}.json.gz'
    goals = flight.ROOT/'results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),ref,goals,kine.MODEL,base.motor.BANK,drop.optical.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(f.__file__) for f in (t,t.A,long,policy,m,base,base.source,base.motor,base.motor.cam,
        base.motor.path,base.access,base.timing.native,base.timing.advance,base.timing.advance.a,
        tool,tool.half_table,skill,drop,kine,flight))
    data = {r['launch']:(s,r['h']) for _,s,r,_,_ in base.source.inputs(files)}
    arm,player = kine.Arm(),base.motor.Motor(False)
    offset = drop.learn(arm,slot)[0]['all']
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,_ = tool.setup(t,core,drop.table.ANGLES[slot]/tool.STEP,files)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for old in _read(ref)['rows']:
                s,h = data[old['launch']]
                assert h==old['h']
                targets = {r['sign']:r['goals'] for r in _read(goals)['queries'] if r['launch']==old['launch']}
                base.access.relocate(a,s,body,long,np.zeros(3))
                rows.append(compare(a,body,sim,guard,t,long,s,h,old,offset,targets,arm,player))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
