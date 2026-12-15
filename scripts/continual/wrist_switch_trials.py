"""CL283. Factor the pre-contact optical history from the wrist correction."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import signal_trials as states,surface_switch as switch,edge_score as edge
from .joint_trials import (agent,policy,native,source,access,setup,ANGLE,SHIFTS,motor,
                           half_table,blade_rotation,digest,_read,_write,LEVELS)

ROOT = Path('artifacts/cl283_wrist_switch')
ORDERS = ('muted_first','regular_first','regular','muted')
READERS = ('keep','forget','off')


def surface(order,i,n):
    if order in ('regular','muted'):
        return order
    outer = 3*i//n!=1
    return 'muted' if outer==(order=='muted_first') else 'regular'


def actions(player,h,observer):
    f,d = policy.forecast(player.base,h)
    theta,on = observer.read()
    pred = f+d@theta if on else f
    tapes = np.stack([player.move(h,pred,on,k*source.job.STEP)[0] for k in SHIFTS])
    return tapes,dict(f=pred.tolist(),on=on,p=observer.prob),d,f


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    start = process_time()
    meta = edge.ROOT/'results.json'
    ref = _read(meta)
    assert ref['passed'] and all(digest(k)==v for k,v in ref['pins'].items())
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta,motor.BANK,bodymap.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (states,states.job,states.repeat,states.prior,states.prior.session,states.prior.test,
                 states.job.live,agent,agent.tool,policy,policy.control,policy.prior,switch,source,source.job,
                 access,blade_rotation,half_table,motor,motor.prior,motor.path,motor.cam,native,native.old,
                 native.source,native.trial.stand,t,t.A,long,native.advance,native.advance.a,bodymap))
    data = list(states.inputs(files))
    assert [r['launch'] for _,_,r,_,_ in data]==ref['launch']
    _,train,_ = source.load(files)
    practice = agent.tool.Practice(train['forecast'],train['award'])
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,settings = setup(t,core,SHIFTS[slot]*ANGLE/source.job.STEP,files)
    player = agent.Player(motor.Motor(False),bodymap.Arm(),practice,'full')
    sessions = {}
    branches = 0
    margins = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for panel,n in enumerate((15,13,12)):
            group = [v for v in data if v[0]==panel]
            assert len(group)==n
            memory = {(order,reader):switch.Memory(reader=='forget') for order in ORDERS for reader in READERS}
            rows = []
            for i,(_,s,r,original,tracks) in enumerate(group):
                access.relocate(a,s,body,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                row = dict(launch=r['launch'],streams={})
                for mode in ('regular','muted'):
                    keys = [k for k in memory if surface(k[0],i,n)==mode]
                    plans = [actions(player,r['h'],memory[k]) for k in keys]
                    u = np.concatenate([p[0] for p in plans])
                    unique,inv = np.unique(u,axis=0,return_inverse=True)
                    assert abs(unique).max()<=.8
                    with native.source.surface(a,sim,LEVELS[mode]):
                        result = native.branch(t,long,a,sim,body,s,14,unique)
                    win = result['award'][:,0]
                    branches += len(unique)+2*int(win.sum())
                    side = half_table.outcome(win,result['landing'])
                    stable = result['award'].all(1)
                    approach = result['approach']
                    hit = approach[:,18]==1
                    label = motor.cam.measurement(tracks[mode])
                    assert label is not None
                    if hit.any():
                        margin = float(min(60*approach[hit,0]-label[0]))
                        assert margin>0
                        margins.append(margin)
                    for k,(_,info,d,f),ids in zip(keys,plans,inv.reshape(-1,3),strict=True):
                        order,reader = k
                        if reader!='off':
                            memory[k].write(d,label[1]-f)
                        elif slot==0 and mode=='regular':
                            assert win[ids[0]]==original
                        row['streams'].setdefault(order,{})[reader] = dict(info,award=side[ids].tolist(),
                               stable=stable[ids].tolist(),hit=hit[ids].tolist())
                rows.append(row)
            sessions[str(panel)] = rows
            print(slot,panel,branches,round(process_time()-start,1),flush=True)
    a.close()
    stock.close()
    _write(ROOT/f'slot-{slot}.json',dict(rows=sessions,branches=branches,margin=min(margins),cpu=process_time()-start,
           settings=settings,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
