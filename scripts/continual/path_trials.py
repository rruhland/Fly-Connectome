"""CL222. Privileged practice, then matched joint programs from the actual starting states."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import path_condition as p, motion_steps_score as old
from .low_edge import impact,trial,advance,stand,cap,LEAD,digest,_read,_write

ROOT = Path('artifacts/cl222_path_condition')


def contact(b,m,i,h):
    t = m['approach'][i,h,0]+(b['start_pad'][i]-LEAD+b['lead'][i]-.125)/60
    pre = m['pre'][i,h]
    return pre[:3],pre[3:6],t


def reference(b,m,i,h,limits):
    stride,lo,hi = limits[:,:5]
    u = m['u'][i,h,LEAD-b['lead'][i]:]
    path = [b['at_cue'][i,5:]]
    for step in u:
        path.append(np.clip(path[-1]+stride*step,lo,hi))
    return np.stack(path)


def practice(b,m,arm,limits):
    rows = []
    for i,h in zip(*np.where(m['outcome'][:103,:11,0])):
        x,v,t = contact(b,m,i,h)
        a = m['approach'][i,h]
        q = a[10:15]
        n = a[7:10]
        sign = np.sign(n[1])
        jac = arm.tangent(q)
        jac[3:] *= sign
        r = reference(b,m,i,h,limits)
        rows.append(dict(index=int(i),option=int(h),key=p.key(x,v,t),x=x,v=v,t=t,r=r,q=q,
                        jac=jac,normal=n*sign,out=m['exit'][i,h,2:5],initial=b['at_cue'][i],
                        stable=m['outcome'][i,h].all()))
    return p.local_bank(rows)


def plans(b,m,i,bank,limits):
    cue = m['u'][i,0,:LEAD-b['lead'][i]]
    commands = [m['u'][i,[0,11]]]
    info = []
    for name in p.ROLES:
        obs = p.optical(b['cue'][i],b['estimate'][i]) if name=='optical' else contact(b,m,i,0)
        u,meta = p.predict(bank,obs,b['at_cue'][i],limits,name)
        assert len(u)==4
        commands.append(np.concatenate([np.broadcast_to(cue,(4,*cue.shape)),u[:,:46-len(cue)]],axis=1))
        info.append(meta)
    return np.concatenate(commands),np.stack(info)


def execute(t,long,a,sim,body,s,start,tapes):
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    y = np.zeros((len(tapes),3),bool)
    with patch.object(advance,'LEAD',LEAD-start):
        out,pre = advance.extended(a,sim,c,bool(s['latch']),tapes[:,start:])
        y[:,0] = out['legal']
        # Reproduce the entire original control record including nominal failures.
        ids = np.r_[0:2,2+np.flatnonzero(y[2:,0])]
        for k,dz in enumerate((-.001,.001),1):
            cut = t.A.shifted(a,c,dz)
            z,_ = advance.extended(a,sim,cut,bool(s['latch']),tapes[ids,start:])
            y[ids,k] = z['legal']
    return dict(outcome=y,approach=out['approach'],exit=out['exit'],pre=pre)


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    start = process_time()
    d,b,m,files = old.load()
    assert not set(b['launch'][:103])&set(b['launch'][103:])
    files.update([body.MODEL,Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(j.__file__) for j in (t,t.A,long,body,p,old,old.capture,impact,stand,advance,advance.a,trial,cap.cap))
    states = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,motor,sim,stock = stand.setup(t)
    arm = body.Arm()
    bank = practice(b,m,arm,motor.limits)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in np.flatnonzero(d['panel']==1)[slot::4]:
            u,meta = plans(b,m,i,bank,motor.limits)
            assert abs(u).max()<=.80000001
            response = execute(t,long,a,sim,motor,states[i],b['start_pad'][i],u)
            for k in ('approach','outcome'):
                np.testing.assert_array_equal(response[k][:2],m[k][i,[0,11]])
            rows.append(dict(index=i,meta=meta,u=u,**response))
    a.close()
    stock.close()
    data = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(data,limits=motor.limits,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,bank=[[r['index'],r['option']] for r in bank],
        pins={str(Path(f).resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
