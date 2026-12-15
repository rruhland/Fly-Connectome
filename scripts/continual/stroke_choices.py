"""CL154. Pair actual joint preparations and strikes on common recorded arrivals."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import arc_family as arc,live_high as high,credit_cue as phase
from .arc_family import source,advance,stand,tracking,windup,LEAD,cap,_read,_write,digest

ROOT = Path('artifacts/cl154_stroke_choices')
PLAN = ROOT/'PROTOCOL.md'
OPTIONS = ('stock','arc','face')


def prepare(d,w,limits,motor,paid_at):
    stride,lo,hi = limits[:,:5]
    u = np.tile(d['u'][0,:LEAD],(3,1,1))
    j = next(j for j,h in enumerate(w['pre']) if phase.eligible('credit',h['x'],paid_at<w['t']-LEAD+j))
    assert j>=d['start_pad'] and j==LEAD-d['lead']
    first = w['pre'][j]
    x = first['x']
    np.testing.assert_array_equal(d['early'],motor.forecast(x))
    q,v,_t,_dt = arc.target(d['early'])
    predicted = motor.forecast(high.early.project(x))
    z = motor.value(predicted,limits)
    aims = np.clip([q-6*v,z[:5]-6*z[5:10]],lo,hi)
    ref = np.tile(first['ref'][:5],(2,1))
    for k in range(j,LEAD):
        u[1:,k] = np.clip((aims-ref)/stride,-.8,.8)
        ref = np.clip(ref+stride*u[1:,k],lo,hi)
    return u,predicted,np.r_[first['q'][:5],first['ref'][:5]]


def tapes(prefix,state,limits,motor,F,bank,opt,w,f):
    u = np.zeros((3,3,LEAD+32,5))
    u[:,:,:LEAD] = prefix[:,None]
    x = np.array(w['ticks'][0]['x'])
    z = motor.value(f,limits)
    for k,r in enumerate(state):
        tick = dict(x=x,q=r[:5],ref=r[5:])
        u[k,0,LEAD:] = F.gesture(tick,limits,bank,1)
        with patch.object(arc,'active',lambda _:True):
            u[k,1,LEAD:] = arc.issue(F,opt,bank,w,f,r[:5],r[5:],limits)[0][-1]
        u[k,2,LEAD:] = high.face.motion(r[5:],limits,z[None])[0]
    assert np.max(abs(u))<=.8+1.e-10
    return u.reshape(9,LEAD+32,5)


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    prior,panel,_,files = source.load()
    check = arc.ROOT/'checks.json'
    assert all(digest(f)==h for f,h in _read(check)['pins'].items())
    files.update([PLAN,Path(__file__),check,arc.ROOT/'motions.npz',high.face.DATA,
                  high.face.ROOT/'checks.json',body.MODEL,F.BANK])
    files.update(Path(o.__file__) for o in (source,cap,arc,high,high.face,high.face.w,high.early,phase,
               advance,advance.a,windup,tracking,stand,body,opt,long,t.A,F,F.Q.K,F.Q.T,F.W.M,F.Q.L))
    motor = high.Motor()
    with np.load(source.ROOT/f'cuts-{slot}.npz') as f,np.load(arc.ROOT/'motions.npz') as g,np.load(F.BANK) as b:
        s,prev,bank = dict(f),dict(g),dict(b)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for j,(i,k,p) in enumerate(cap.points(files)):
            if j%4!=slot:
                continue
            assert p['card']['id'] not in motor.practiced
            d = {key:v[j] for key,v in prior.items()}
            assert d['index']==i==prev['index'][j]
            w = p['windows'][k]
            assert p['credit'][k-1]['legal']
            prefix,estimate,at_cue = prepare(d,w,m.limits,motor,p['credit'][k-1]['t'])
            n, = np.flatnonzero(s['i']==i)
            args = (np.zeros_like(m.actor.gain),s['q'][n],s['prev'][n],s['ref'][n],m.limits[0])
            c = long.P.cache._Cut(s['state'][n],bool(s['received'][n]),args)
            latch = bool(s['latch'][n])
            pad = d['start_pad']
            lead = LEAD-pad
            with patch.object(advance,'LEAD',lead),patch.object(windup,'LEAD',lead):
                z = np.pad(prefix[:,pad:],((0,0),(0,32),(0,0)))
                state = windup.measure(a,sim,c,latch,z)[1]
                np.testing.assert_allclose(state[0],d['state'][0],rtol=0.,atol=1.e-10)
                u = tapes(prefix,state,m.limits,motor,F,bank,opt,w,d['forecast'])
                fixed = 3*int(prev['early'][j])+int(prev['active'][j])
                np.testing.assert_allclose(u[[0,fixed]],prev['u'][j,[0,4]],rtol=0.,atol=1.e-10)
                out,pre = advance.extended(a,sim,c,latch,u[:,pad:])
                labels = [out['legal']]
                for dz in (-.001,.001):
                    moved = t.A.shifted(a,c,dz)
                    labels.append(advance.extended(a,sim,moved,latch,u[:,pad:])[0]['legal'])
                y = np.stack(labels,axis=1).astype(bool)
                np.testing.assert_array_equal(y[[0,fixed]],prev['outcome'][j,[0,4]])
                np.testing.assert_array_equal(out['approach'][[0,fixed]],prev['approach'][j,[0,4]])
                rows.append(dict(index=i,group=panel[j],launch=p['card']['id'],leg=k,cue=d['early'],estimate=estimate,
                       onset=d['forecast'],at_cue=at_cue,state=state,u=u,start_pad=pad,lead=d['lead'],fixed=fixed,
                       pre=pre,approach=out['approach'],outcome=y,landing=out['landing'],exit=out['exit']))
            if len(rows)%10==0:
                print(slot,len(rows),round(process_time()-start,1),flush=True)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
