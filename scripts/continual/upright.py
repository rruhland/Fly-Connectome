"""CL150. A matched pair of high strikes with different shoulder travel."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import upright_capture as cap, upright_fast, advance, preview, windup, tracking, stand
from .upright_capture import ROOT,PLAN,LEAD,grid,_read,_write,digest

ROLES = ('stock','split','shoulder','split_hold','shoulder_hold',
         'early_split','early_shoulder','early_split_hold','early_shoulder_hold','future_split','future_shoulder')


def active(f):
    return bool(abs(f[0])<.16 and f[1]>1.29)


def pose(f,shoulder,hold):
    p = -np.arcsin(np.clip((f[0]+.0055)/.146,-.8,.8))
    middle = (-.74,-1.35,.29) if shoulder else (-1.05,-.80,.05)
    q = np.array([p,*middle,-.737-.87*p])
    rate = np.zeros(5) if hold else np.array([0,.030,.018,.013,0])
    return q,rate,60*f[2]+1.5


def prefix(history,original,limits,forecast,f):
    stride,lo,hi = limits[:,:5]
    moves = np.tile(original,(len(ROLES),1,1))
    j = next((j for j,r in enumerate(history) if preview.cue(r['x'])),LEAD)
    if j==LEAD:
        return moves,0,np.full(6,np.nan)
    early = forecast(history[j]['x'])
    for i,role in enumerate(ROLES):
        if not role.startswith(('early','future')):
            continue
        cue = early if role.startswith('early') else f
        if not active(cue):
            continue
        q,v,_ = pose(cue,'shoulder' in role,'hold' in role)
        aim = np.clip(q-6*v,lo,hi)
        ref = np.array(history[j]['ref'][:5])
        for n in range(j,LEAD):
            moves[i,n] = np.clip((aim-ref)/stride,-.8,.8)
            ref = np.clip(ref+stride*moves[i,n],lo,hi)
    return moves,LEAD-j,early


def study(F,opt,bank,t,a,sim,c,latch,p,w,limits):
    tick = w['ticks'][0]
    x = np.asarray(tick['x'])
    f = opt.flight(x)
    original = np.array(p['actions'][w['t']-LEAD:w['t']])[:,:5]
    moves,lead,early = prefix(w['pre'],original,limits,opt.flight,f)
    starts,inv = np.unique(moves,axis=0,return_inverse=True)
    z = np.pad(starts,((0,0),(0,32),(0,0)))
    state = windup.measure(a,sim,c,latch,z)[1][inv]
    np.testing.assert_allclose(state[0],np.r_[tick['q'][:5],tick['ref'][:5]],rtol=0.,atol=1.e-9)
    u = np.pad(moves,((0,0),(0,32),(0,0)))
    for i,role in enumerate(ROLES):
        h = dict(x=x,q=state[i,:5],ref=state[i,5:])
        if i and active(f):
            q,rate,eta = pose(f,'shoulder' in role,'hold' in role)
            u[i,LEAD:] = tracking.motion(h['ref'],limits,q,eta,rate,np.zeros((1,5)))[0]
        else:
            u[i,LEAD:] = F.gesture(h,limits,bank,1)
    tapes,idx = np.unique(u,axis=0,return_inverse=True)
    assert np.max(abs(tapes))<=.8+1.e-10
    out,pre = advance.extended(a,sim,c,latch,tapes)
    labels = [out['legal']]
    for dz in (-.001,.001):
        shifted = t.A.shifted(a,c,dz)
        labels.append(advance.extended(a,sim,shifted,latch,tapes)[0]['legal'])
    return dict(u=u,forecast=f,early=early,lead=lead,state=state,pre=pre[idx],exit=out['exit'][idx],
                approach=out['approach'][idx],outcome=np.stack(labels,axis=1)[idx].astype(bool),
                calls=len(starts)+3*len(tapes))


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    src = ROOT/f'cuts-{slot}.json'
    assert all(digest(k)==v for k,v in _read(src)['pins'].items())
    prior,_,files = grid.load()
    files.update([Path(__file__),Path(upright_fast.__file__),PLAN,src,src.with_suffix('.npz'),F.BANK])
    files.update(Path(o.__file__) for o in (cap,advance,advance.a,preview,windup,tracking,stand,
                                            long,t.A,F,F.Q.K,F.Q.T,F.W.M,F.Q.L,opt))
    with np.load(src.with_suffix('.npz')) as fd,np.load(F.BANK) as b:
        d,bank = dict(fd),dict(b)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),
          patch.object(advance,'LEAD',LEAD),patch.object(windup,'LEAD',LEAD)):
        for i,k,p in cap.points(files):
            if i not in d['i']:
                continue
            n, = np.flatnonzero(d['i']==i)
            args = (np.zeros_like(m.actor.gain),d['q'][n],d['prev'][n],d['ref'][n],m.limits[0])
            c = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),args)
            window = p['windows'][k]
            if i==11:
                import sys
                window = dict(window,pre=window['pre'][1:])
                with (patch.object(sys.modules[__name__],'LEAD',13),patch.object(advance,'LEAD',13),
                      patch.object(windup,'LEAD',13)):
                    row = study(F,opt,bank,t,a,sim,c,bool(d['latch'][n]),p,window,m.limits)
                row['u'] = np.pad(row['u'],((0,0),(1,0),(0,0)))
            else:
                row = study(F,opt,bank,t,a,sim,c,bool(d['latch'][n]),p,window,m.limits)
            row['start_pad'] = int(i==11)
            np.testing.assert_allclose(row['u'][0,LEAD:],prior['u'][i,0],atol=1.e-9,rtol=0.)
            assert row['outcome'][0,0]==prior['outcome'][i,0,0]
            assert row['approach'][0,18]==prior['approach'][i,0,18]
            rows.append(dict(index=i,**row))
            print(slot,i,len(rows),round(process_time()-start,1),flush=True)
    path = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    import sys
    import os
    sys.setrecursionlimit(5000)
    if len(sys.argv)>1:
        slot = int(sys.argv[1])
        run(slot,sorted(os.sched_getaffinity(0))[slot])
    else:
        cap.batch(run,'trial')
