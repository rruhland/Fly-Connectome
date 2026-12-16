"""Compare observed separation with a drag-only diagnostic, never a training label."""
from pathlib import Path
import numpy as np
from .exit_audit import ROOT,digest,_read,_write


def flight(pos,vel):
    p,v = np.asarray(pos,float).copy(),np.asarray(vel,float).copy()
    h = 1/240
    net = np.full(len(p),-10.)
    land = np.full((len(p),2),np.nan)
    for _ in range(360):
        a = -.13*np.linalg.norm(v,axis=1,keepdims=True)*v-[0,0,9.81]
        step = h*(v+.5*h*a)
        nxt = p+step
        k = (p[:,1]<0)&(nxt[:,1]>=0)
        net[k] = p[k,2]-p[k,1]*step[k,2]/step[k,1]-.9325
        k = (p[:,2]>.78)&(nxt[:,2]<=.78)&np.isnan(land[:,0])
        land[k] = p[k,:2]+step[k,:2]*((.78-p[k,2])/step[k,2])[:,None]
        if np.isfinite(land).all():
            break
        p = nxt
        v += h*a
    ok = (net>0)&(land[:,1]>0)&(land[:,1]<=1.37)&(abs(land[:,0])<=.7625)
    return np.where(ok,np.where(land[:,0]<0,-1,1),0)


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-9)


def stats(pairs):
    def values(col,key):
        return np.array([r[col][key] for r in pairs])
    def med(x):
        return float(np.median(x))
    a,b = [values(i,'exit') for i in (0,1)]
    assert np.all(a[:,1]==1) and np.all(b[:,1]==1)
    p = a[:,5:8]
    va,vb = a[:,2:5],b[:,2:5]
    goal = values(0,'requested')
    speed = np.linalg.norm(va,axis=1,keepdims=True)
    old = np.linalg.norm(vb,axis=1,keepdims=True)
    outcomes = {}
    for k,v in dict(actual=va,requested=goal,restore_speed=unit(va)*old,
                    restore_direction=unit(vb)*speed,restore_both=vb).items():
        side = flight(p,v)
        outcomes[k] = dict(legal=int(np.count_nonzero(side)),targets=int(np.sum(side==values(0,'sign'))),
                           agrees=int(np.sum(side==values(0,'side'))))
    def measures(i,v):
        incident = values(i,'incoming')
        dot = (unit(v-incident)*unit(goal-incident)).sum(1)
        return dict(surface=med(values(i,'surface')),center=med(values(i,'center')),face=int(values(i,'face').sum()),
                    radial_mm=med(values(i,'radius')*1000),speed=med(np.linalg.norm(v,axis=1)),
                    forward=med(v[:,1]),up=med(v[:,2]),forward_mae=float(abs(v[:,1]-goal[:,1]).mean()),
                    up_mae=float(abs(v[:,2]-goal[:,2]).mean()),impulse_deg=med(np.degrees(np.arccos(dot.clip(-1,1)))))
    delta = va[:,1]-vb[:,1]
    return dict(n=len(pairs),launches=len(set(values(0,'launch'))),slower=int((delta<0).sum()),
                delta=med(delta),timing_ms=med((values(0,'tick')-values(1,'tick'))*1000/60),
                steering=measures(0,va),original=measures(1,vb),flights=outcomes)


def report():
    files = {Path(__file__)}
    cpu,rows = 0.,[]
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        rows.extend(d['rows'])
    def subset(role):
        return {(r['slot'],r['launch'],r['sign']):r for r in rows if r['role']==role}
    a,b = subset('all'),subset('original')
    assert a.keys()==b.keys() and len(a)==96
    pairs = [(x,b[k]) for k,x in a.items() if x['hit']]
    lost = [(x,y) for x,y in pairs if not x['side'] and y['side']]
    kept = [(x,y) for x,y in pairs if x['side'] and y['side']]
    assert (len(pairs),len(lost),len(kept))==(84,19,57)
    displaced,held,all_hits = map(stats,(lost,kept,pairs))
    return dict(displaced=displaced,held=held,hits=all_hits,
           speed=3*displaced['slower']>=2*len(lost) and displaced['delta']<-.5,
           goal_miss=all_hits['flights']['requested']['legal']<.75*len(pairs),
           cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k!='pins'})
