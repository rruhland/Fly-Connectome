"""CL118. Transport an entire practiced reference relative to its intended strike."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import drive_recall as bank,payload_score as payload
from .drive_recall import b,w,trial,policy,_read,_write,digest

ROOT = Path('artifacts/cl118_swing_path')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'trial.npz'


def signs(f):
    s = 1 if f[0]<0 else -1
    return np.array([s,1,1,1,s])


def path_motion(ref,limits,paths,clocks,values,f):
    stride,lo,hi = limits[:,:5]
    ticks = np.arange(1,33)[None]
    rise = values[:,10:11]-8
    source = clocks[:,None]-8
    assert np.min(source)>0 and np.min(rise)>0
    blend = np.maximum(1-ticks/rise,0.)
    clock = np.minimum(np.where(ticks<rise,source*ticks/rise,source+ticks-rise),32.)
    i = np.floor(clock).astype(int)
    frac = (clock-i)[:,:,None]
    paths = paths*signs(f)
    ix = np.arange(len(paths))[:,None]
    target = paths[ix,i]*(1-frac)+paths[ix,np.minimum(32,i+1)]*frac
    remaining = ref[:5]-values[:,:5]-paths[:,0]
    goals = target+values[:,None,:5]+remaining[:,None]*blend[:,:,None]
    now = np.broadcast_to(ref[:5],(len(paths),5)).copy()
    u = np.empty_like(goals)
    for j in range(32):
        u[:,j] = np.clip((np.clip(goals[:,j],lo,hi)-now)/stride,-.8,.8)
        now += stride*u[:,j]
    return u


def demonstrations(files,opt,center,limits):
    paths = [w.transfer.memory.DATA,w.transfer.DATA]
    files.update(paths+[w.base.DATA,w.base.ROOT/'cases.json',policy.DATA,payload.ROOT/'original.json'])
    with np.load(w.base.DATA) as f,np.load(policy.DATA) as g,np.load(b.DATA) as h:
        forecasts = np.stack([opt.flight(x) for x in f['onset']])
        wanted,omitted = dict(g),set(h['launch'])
    initial,_ = payload.load('original')
    rows = _read(w.base.ROOT/'cases.json')['rows']
    records = w.medoids(paths,forecasts,center)
    offsets,times,ids = [],[],[]
    for idx in sorted(records):
        if rows[idx]['launch'] in omitted:
            continue
        i = len(ids)
        z,f,ref = records[idx],forecasts[idx],initial['ref'][idx]
        assert wanted['launch'][i]==rows[idx]['launch']
        np.testing.assert_array_equal(z,wanted['strokes'][i])
        np.testing.assert_array_equal(w.key(f),wanted['keys'][i])
        stroke = w.reflect(z,f,center)
        stroke[10] += 60*f[2]
        u = policy.motion(ref,limits,stroke[None])[0]
        history = ref[:5]+np.vstack([np.zeros(5),np.cumsum(u*limits[0,:5],axis=0)])
        path = (history-stroke[:5])*signs(f)
        check = path_motion(ref,limits,path[None],stroke[None,10],stroke[None],f)
        np.testing.assert_allclose(check[0],u,rtol=0.,atol=1.e-12)
        offsets.append(path)
        times.append(stroke[10])
        ids.append(idx)
    assert len(ids)==61
    return np.stack(offsets),np.array(times),np.array(ids),wanted


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    start = process_time()
    files = {PLAN,Path(__file__),DATA,b.DATA,body.MODEL}
    files.update(Path(o.__file__) for o in (bank,payload,trial,b,b.stand,policy,w,w.transfer.t,long,opt,body,s.D,s.A,s.C))
    previous = {}
    for panel in range(2):
        path = bank.ROOT/f'shots-{panel}-0.json'
        assert all(digest(k)==v for k,v in _read(path)['pins'].items())
        files.add(path)
        with np.load(path.with_suffix('.npz')) as f:
            for i,idx in enumerate(f['index']):
                previous[tuple(idx)] = {k:f[k][i] for k in f}
    a,m,sim,stock = b.stand.setup(s)
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    paths,times,ids,d = demonstrations(files,opt,center,m.limits)
    mem = policy.encode(arm,d['keys'],d['strokes'])
    records = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,(idx,p,window,c,latch,_) in enumerate(b.records(m,long,files)):
            if idx not in previous:
                continue
            old = previous[idx]
            tick = {k:np.asarray(v) for k,v in window['ticks'][0].items()}
            f = opt.flight(tick['x'])
            ref = tick['ref']
            result = bank.proposals(mem,f,center,tick['q'],ref,m.limits,0.)
            z = result['values']
            np.testing.assert_array_equal(z,old['values'])
            j = int(np.argmin(result['dist']))
            direct = policy.motion(ref,m.limits,z)
            u = path_motion(ref,m.limits,paths,times,z,f)
            with np.load(b.DATA) as known:
                base = known['u'][i]
            tapes = np.concatenate([base[None],direct[j:j+1],u])
            obs = trial.measure(s,a,sim,c,latch,tapes)
            np.testing.assert_array_equal(obs['survived'][:2],old['survived'][[0,j+1]])
            np.testing.assert_allclose(obs['approach'][:2],old['approach'][[0,j+1]],atol=1.e-10,rtol=0.)
            records.append(dict(index=i,panel=idx[0],nearest=j,dist=result['dist'],u=u,
                         difference=np.max(abs(u-direct),axis=(1,2)),base=old['survived'],
                         baseline_hit=old['approach'][:,18]==1,**obs))
            print(i,len(records),round(process_time()-start,2),flush=True)
    assert len(records)==len(previous)==18
    np.savez_compressed(DATA,ids=ids,paths=paths,times=times,
                        **{k:np.stack([r[k] for r in records]) for k in records[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
                 pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    run()
