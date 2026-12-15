"""CL161–162. Matched early preparation, native onset, and one optical update."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import gap_forecast_score as prior, unseen_capture as test
from .stroke_choices import arc,advance,windup,stand,cap,LEAD,_read,_write,digest

MOTOR = None


def targets(motor,f,limits,role):
    q,v,t = motor.target(f,role,limits)
    return lambda phase: np.clip(motor.pose(q,v,phase,role),*limits[1:,:5]),t


def motion(motor,f,limits,role,ref):
    goal,t = targets(motor,f,limits,role)
    r = np.array(ref[:5])
    u = np.empty((32,5))
    stride,lo,hi = limits[:,:5]
    for j in range(len(u)):
        p = goal(min(3.,max(-6.,j+3.-t)))
        u[j] = np.clip((p-r)/stride,-.8,.8)
        r = np.clip(r+stride*u[j],lo,hi)
    return u,goal(0.),t


def refresh(motor,opt,w,f,limits,role,ref):
    u,q,t = motion(motor,f,limits,role,ref)
    x = w['ticks'][6]['x'] if len(w['ticks'])>6 else None
    if role!='no_refresh' and x is not None and x[4]<-.85:
        for step in u[:6]:
            ref = np.clip(ref+limits[0,:5]*step,*limits[1:,:5])
        new,q,t = motion(motor,opt.flight(x),limits,role,ref)
        u[6:] = new[:26]
        t += 6
    return u,q,t


def prepare(motor,w,d,limits,role):
    stride,lo,hi = limits[:,:5]
    prep = d['u'][0,:LEAD].copy()
    j = LEAD-d['lead']
    r = np.array(w['pre'][j]['ref'][:5])
    goal,_ = targets(motor,d['estimate'],limits,role)
    aim = goal(-6.)
    for i in range(j,LEAD):
        prep[i] = np.clip((aim-r)/stride,-.8,.8)
        r = np.clip(r+stride*prep[i],lo,hi)
    return prep


def tapes(motor,d,w,m,player,a,sim,c,latch,F,bank,opt):
    limits,pad = m.limits,d['start_pad']
    f = d['onset']
    early,ge = player.prepare(d['cue'],d['estimate'],d['at_cue'])
    first = motor.use(d['estimate'],ge)
    prep = [d['u'][0,:LEAD]]
    for role in motor.ROLES:
        prep.append(prepare(motor,w,d,limits,role))
    prep.append(prep[1] if first else d['u'][d['fixed'],:LEAD])
    lead = LEAD-pad
    u = np.pad(np.array(prep)[:,pad:],((0,0),(0,32),(0,0)))
    state = windup.measure(a,sim,c,latch,u)[1]
    np.testing.assert_allclose(state[0],d['state'][0],rtol=0.,atol=1.e-9)
    late,gl = player.strike(f,d['at_cue'])
    last = motor.use(f,gl)
    q,t = [],[]
    for j,b in enumerate(state):
        if j==0 or (j==len(u)-1 and not last):
            h = dict(x=np.asarray(w['ticks'][0]['x']),q=b[:5],ref=b[5:])
            if j==0:
                v = F.gesture(h,limits,bank,1)
            else:
                v = arc.issue(F,opt,bank,w,f,b[:5],b[5:],limits)[0][-1]
            goal,clock = np.full(5,np.nan),np.nan
        else:
            role = motor.ROLES[j-1] if j<len(u)-1 else motor.ROLES[0]
            v,goal,clock = refresh(motor,opt,w,f,limits,role,b[5:])
        u[j,lead:] = v
        q.append(goal)
        t.append(clock)
    assert np.max(abs(u))<.800000001
    np.testing.assert_allclose(u[0],d['u'][0,pad:],atol=1.e-10,rtol=0.)
    if not first and not last:
        np.testing.assert_allclose(u[-1],d['u'][d['fixed'],pad:],atol=1.e-10,rtol=0.)
    return u,dict(q=np.array(q),clock=np.array(t),first=first,last=last,forecast=np.stack([ge,gl]))


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    motor = MOTOR
    root = motor.ROOT
    data,_,files = prior.source.load()
    result = prior.ROOT/'results.json'
    assert all(digest(k)==v for k,v in _read(result)['pins'].items())
    files = set(files)|{root/'PROTOCOL.md',Path(__file__),result,F.BANK}
    files.update(Path(o.__file__) for o in (prior,prior.policy,prior.source,motor,test,cap,advance,advance.a,
                  windup,arc,arc.tracking,stand,t.A,long,F,opt,F.Q.K,F.Q.T,F.W.M,F.Q.L))
    player = prior.train(data[0],'both')
    with np.load(F.BANK) as f:
        bank = dict(f)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for panel,src in enumerate((cap,test)):
            path = src.ROOT/f'cuts-{slot}.npz'
            files.update([path,path.with_suffix('.json')])
            with np.load(path) as f:
                s = dict(f)
            for j,(i,k,p) in enumerate(src.points(files)):
                if j%4!=slot:
                    continue
                d = {key:v[j] for key,v in data[panel].items()}
                assert i==d['index'] and k==d['leg'] and p['card']['id']==d['launch']
                n, = np.flatnonzero(s['i']==i)
                args = (np.zeros_like(m.actor.gain),s['q'][n],s['prev'][n],s['ref'][n],m.limits[0])
                c = long.P.cache._Cut(s['state'][n],bool(s['received'][n]),args)
                latch,pad = bool(s['latch'][n]),d['start_pad']
                with patch.object(advance,'LEAD',LEAD-pad),patch.object(windup,'LEAD',LEAD-pad):
                    u,stats = tapes(motor,d,p['windows'][k],m,player,a,sim,c,latch,F,bank,opt)
                    out,pre = advance.extended(a,sim,c,latch,u)
                    labels = [out['legal']]
                    for dz in (-.001,.001):
                        moved = t.A.shifted(a,c,dz)
                        labels.append(advance.extended(a,sim,moved,latch,u)[0]['legal'])
                y = np.stack(labels,axis=1).astype(bool)
                np.testing.assert_array_equal(y[0],d['outcome'][0])
                np.testing.assert_array_equal(out['approach'][0],d['approach'][0])
                if not stats['first'] and not stats['last']:
                    np.testing.assert_array_equal(y[-1],d['outcome'][d['fixed']])
                rows.append(dict(panel=panel,index=i,group=d['group'],leg=k,launch=d['launch'],
                           u=np.pad(u,((0,0),(pad,0),(0,0))),pre=pre,outcome=y,
                           approach=out['approach'],exit=out['exit'],landing=out['landing'],**stats))
                if len(rows)%10==0:
                    print(root,slot,len(rows),round(process_time()-start,1),flush=True)
    dest = root/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


def batch(motor):
    global MOTOR
    MOTOR = motor
    with patch.object(cap.cap,'ROOT',motor.ROOT):
        cap.cap.batch(run,'trial')
