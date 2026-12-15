"""CL063. Distill earlier high lateral drives into direct joint targets."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import posture_transfer as transfer, motion_response as m, body_transfer as base, payload
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl063_wing_drive')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'drives.npz'
ROLES = ('original','local','nearest','average','shuffled')
SCALE = np.array([.1,.07,.05,1.,1.,1.])


def trigger(f):
    return abs(f[0])>.18 and f[1]>1.18


def key(f):
    s = 1. if f[0]<0 else -1.
    return f*np.array([-s,1.,1.,-s,1.,1.])/SCALE


def reflect(z,f,center):
    u = np.array(z,copy=True)
    if f[0]>=0:
        u[...,0] *= -1
        u[...,4] = 2*center-u[...,4]
        u[...,5] *= -1
        u[...,9] *= -1
    return u


def medoids(paths,flights,center):
    samples = {}
    for path in paths:
        with np.load(path) as f:
            winners = f['win']&f['stress'].all(1)
            for i in np.unique(f['index'][winners]):
                assert i not in samples
                take = (f['index']==i)&winners
                goals = f['target'][take]
                row = flights[i]
                values = reflect(np.c_[goals[:,7:12],f['rate'][take],60*(goals[:,0]-row[2])],row,center)
                scale = np.r_[np.full(5,.25),np.full(5,.015),2.]
                costs = np.linalg.norm((values[:,None]-values[None])/scale,axis=-1).sum(1)
                samples[int(i)] = values[costs.argmin()]
    return samples


def readout(x,y,query):
    u = x-query
    squared = (u*u).sum(1)
    weights = np.exp(-(squared-squared.min())/4.)
    weights /= weights.sum()
    z = np.column_stack([np.ones(len(x)),u])
    a = z.T*weights
    local = np.linalg.solve(a@z+np.diag([0]+[.1]*6),a)[0]
    perm = np.random.default_rng(6301).permutation(len(y))
    return np.stack([local@y,y[squared.argmin()],weights@y,local@y[perm]])


def moves(f,ref,limits,center,ids,flights,bank):
    x = np.stack([key(flights[j]) for j in ids])
    y = np.stack([bank[j] for j in ids])
    preds = reflect(readout(x,y,key(f)),f,center)
    preds[:,10] = np.clip(preds[:,10]+60*f[2],3.,31.)
    preds[:,5:10] = np.clip(preds[:,5:10],-.069,.069)
    return np.concatenate([transfer.t.motion(ref,limits,z[:5],z[10],z[5:10],np.zeros((1,5)))
                            for z in preds]),preds


def actual(data,motor,long):
    rows = _read(m.feedback.ROOT/'results.json')['groups']['stand']
    for idx,((i,j,k),r) in enumerate(zip(data['index'],rows,strict=True)):
        assert (i,j,k)==(r['i'],r['j'],r['k'])
        p = _read(m.cap.rd.BASE/f'fixed-{i:02}.json.gz')['points'][j]
        w = p['windows'][k]
        cut = long.P.cache._Cut(data['state'][idx],bool(data['received'][idx]),long.D.args(w,motor,0))
        yield r,p,w,cut,bool(data['latch'][idx])


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental import tt1432_long_cut as long,tt2054_live_policy as player
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    from . import stand
    a,motor,sim,stock = stand.setup(t)
    raw = [transfer.memory.DATA,transfer.DATA]
    meta = [p.parent/'cases.json' for p in raw+[base.DATA]]+[m.ROOT/'checks.json']
    for source in meta:
        assert all(digest(k)==v for k,v in _read(source)['pins'].items())
    center = float(np.pi/2-np.arctan2(*body.Arm().coef[-2:,1][::-1]))
    rows = _read(base.ROOT/'cases.json')['rows']
    with np.load(m.cap.DATA) as f,np.load(player.BANK) as g,np.load(base.DATA) as h:
        data,policy,old = dict(f),dict(g),dict(h)
    np.testing.assert_allclose(center,policy['center'])
    flights = np.stack([opt.flight(x) for x in old['onset']])
    bank = medoids(raw,flights,center)
    groups = payload.groups(t,s,motor)+list(actual(data,motor,long))
    assert len(groups)==224
    records,files = [],set()
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for idx,(r,p,w,c,latch) in enumerate(groups):
            tick = {k:np.asarray(v) for k,v in w['ticks'][0].items()}
            f = opt.flight(tick['x'])
            if idx<203:
                assert r['prefix']==rows[idx]['prefix']
                np.testing.assert_array_equal(f,flights[idx])
            if not trigger(f):
                continue
            launch = r['launch']
            assert launch==p['card']['id']
            if idx<203:
                d = stand.relocate(a,c)
                stand.verify(a,stock,c,d)
                files.add(Path(r['f']))
            else:
                d = c
                files.add(m.cap.rd.BASE/f"fixed-{r['i']:02}.json.gz")
            ids = [j for j in sorted(bank) if rows[j]['launch']!=launch]
            tape = player.gesture(tick,motor.limits,policy,1)
            learned,preds = moves(f,tick['ref'],motor.limits,center,ids,flights,bank)
            u = np.concatenate([tape[None],learned])
            assert u.shape==(5,32,5) and abs(u).max()<=.8
            out = s.D.score(a,sim,d,latch,u)
            win = out['legal'].astype(bool)
            stress = np.zeros((len(win),2),bool)
            if win.any():
                for k,dz in enumerate((-.001,.001)):
                    alt = t.A.shifted(a,d,dz)
                    stress[win,k] = s.D.score(a,sim,alt,latch,u[win])['legal']
            if idx<203:
                assert win[0]==old['win'][idx,1,-1]
                np.testing.assert_array_equal(stress[0],old['stress'][idx,1,-1])
            else:
                assert win[0]==r['won'] and bool(out['approach'][0,18])==r['contact']
            records.append(dict(index=idx,launch=launch,forecast=f,train=np.isin(np.arange(203),ids),
                      target=preds,moves=u,approach=out['approach'],departure=out['exit'],win=win,stress=stress))
            print(idx,launch,win.astype(int),stress.all(1).astype(int),flush=True)
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.update([*raw,*meta,base.DATA,PLAN,DATA,body.MODEL,player.BANK,m.cap.DATA,m.feedback.ROOT/'results.json'])
    files.update(Path(obj.__file__) for obj in (opt,transfer.t,player,stand,long,s.D))
    files.add(Path(__file__))
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,center=center,teachers=sorted(bank),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    run()
