"""CL151. Translate the upright stroke along the optical arm's workspace."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import upright_score as source
from .upright import cap,advance,stand,tracking,windup,LEAD,active,_read,_write,digest

ROOT = Path('artifacts/cl151_arc_family')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('stock','shoulder','arc','clock','refresh')


def target(f):
    x = f[0]+.0055
    mix = np.clip((abs(x)-.05)/.08,0.,1.)
    radius = .083+.063*mix
    p = -np.arcsin(np.clip(x/radius,-.8,.8))
    previous = -np.arcsin(np.clip(x/.146,-.8,.8))
    depth = .146*np.cos(previous)-radius*np.cos(p)
    q = np.array([p,-.50-.24*mix,-1.30-.05*mix,.29*mix,-.737-.87*p])
    return q,np.array([0.,.030,.018,.013,0.]),60*f[2]+1.5,60*depth/max(-f[4],.5)


def preparation(d,w,limits):
    move = d['u'][0,:LEAD].copy()
    f = d['early']
    if active(f):
        q,v,_,_ = target(f)
        aim = np.clip(q-6*v,*limits[1:,:5])
        j = LEAD-d['lead']
        ref = np.array(w['pre'][j]['ref'][:5])
        for n in range(j,LEAD):
            move[n] = np.clip((aim-ref)/limits[0,:5],-.8,.8)
            ref += limits[0,:5]*move[n]
    return move


def follow(f,ref,limits,adjust):
    q,v,eta,dt = target(f)
    t = eta-dt*adjust
    return tracking.motion(ref,limits,q,t,v,np.zeros((1,5)))[0],t


def issue(F,opt,bank,w,f,q,ref,limits):
    ticks = w['ticks']
    if not active(f):
        h = dict(x=np.array(ticks[0]['x']),q=q,ref=ref)
        return [F.gesture(h,limits,bank,1)]*3,[np.nan]*3
    a,t = follow(f,ref,limits,False)
    b,s = follow(f,ref,limits,True)
    c = b.copy()
    last = ticks[6]['x'] if len(ticks)>6 else None
    r = s
    if last is not None and last[4]<-.85:
        current = ref.copy()
        for u in b[:6]:
            current = np.clip(current+limits[0,:5]*u,*limits[1:,:5])
        update,r = follow(opt.flight(last),current,limits,True)
        c[6:] = update[:26]
        r += 6
    return [a,b,c],[t,s,r]


def run():
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    prior,panels,_,files = source.load()
    files.update([PLAN,Path(__file__),Path(source.__file__),source.ROOT/'results.json',F.BANK])
    files.update(Path(o.__file__) for o in (cap,advance,advance.a,windup,tracking,stand,long,t.A,
                                            F,F.Q.K,F.Q.T,F.W.M,F.Q.L,opt))
    with np.load(F.BANK) as f:
        bank = dict(f)
    a,m,sim,stock = stand.setup(t)
    rows = []
    cuts = []
    for slot in range(4):
        with np.load(source.ROOT/f'cuts-{slot}.npz') as f:
            cuts.append(dict(f))
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for j,(i,k,p) in enumerate(cap.points(files)):
            d = {z:v[j] for z,v in prior.items()}
            assert d['index']==i
            s = cuts[j%4]
            n, = np.flatnonzero(s['i']==i)
            args = (np.zeros_like(m.actor.gain),s['q'][n],s['prev'][n],s['ref'][n],m.limits[0])
            c = long.P.cache._Cut(s['state'][n],bool(s['received'][n]),args)
            latch = bool(s['latch'][n])
            w = p['windows'][k]
            pad = d['start_pad']
            lead = LEAD-pad
            with patch.object(advance,'LEAD',lead),patch.object(windup,'LEAD',lead):
                u = np.empty((5,LEAD+32,5))
                u[:2] = d['u'][[0,6]]
                u[2:,:LEAD] = preparation(d,w,m.limits)
                # The optical gate reuses only public prehistory. Measure actual
                # body state after the new preparation in the native cut.
                if active(d['early']):
                    y = np.pad(u[2:3,pad:LEAD],((0,0),(0,32),(0,0)))
                    state = windup.measure(a,sim,c,latch,y)[1][0]
                else:
                    state = d['state'][0]
                moves,eta = issue(F,opt,bank,w,d['forecast'],state[:5],state[5:],m.limits)
                u[2:,LEAD:] = moves
                tapes,idx = np.unique(u[:,pad:],axis=0,return_inverse=True)
                assert np.max(abs(tapes))<=.8+1.e-10
                out,pre = advance.extended(a,sim,c,latch,tapes)
                labels = [out['legal']]
                for dz in (-.001,.001):
                    labels.append(advance.extended(a,sim,t.A.shifted(a,c,dz),latch,tapes)[0]['legal'])
                outcome = np.stack(labels,axis=1)[idx].astype(bool)
                np.testing.assert_array_equal(outcome[:2],d['outcome'][[0,6]])
                np.testing.assert_array_equal(out['approach'][idx[:2]],d['approach'][[0,6]])
                rows.append(dict(index=i,group=panels[j],u=u,eta=eta,active=active(d['forecast']),
                        early=active(d['early']),pre=pre[idx],approach=out['approach'][idx],outcome=outcome,
                        calls=len(tapes)*3+active(d['early']),start_pad=pad))
    path = ROOT/'motions.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    run()
