"""CL078. Offline exchange of three parts of a successful early stroke."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import cross_drive as c,cross_drive_score as score
from .cross_drive import a,w,_read,_write,digest

ROOT = Path('artifacts/cl078_drive_parts')
DATA = ROOT/'parts.npz'
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('own','pose','rate','pose_rate','time','pose_time','rate_time','all','zero_rate','zero_time')


def hybrids(own,other):
    z = np.tile(own,(10,1))
    for bit,part in enumerate((slice(5),slice(5,10),slice(10,11))):
        z[[k for k in range(8) if k&(1<<bit)],part] = other[part]
    z[8,5:10] = 0.
    z[9,10] = 0.
    return z


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    source = c.ROOT/'results.json'
    report = score.report()
    assert report==_read(source)
    files = {Path(o.__file__) for o in (c,score,a.b,w,a.practice.t,s.D,s.A,body,long)}
    files.update([PLAN,Path(__file__),DATA,a.b.DATA,a.DATA,body.MODEL,c.DATA,source])
    with np.load(a.b.DATA) as g,np.load(a.DATA) as h,np.load(c.DATA) as f:
        old,t,d = dict(g),dict(h),dict(f)
    affinity = os.sched_getaffinity(0)
    world,m,sim,_ = a.b.stand.setup(s)
    os.sched_setaffinity(0,affinity)
    center = float(np.pi/2-np.arctan2(*body.Arm().coef[-2:,1][::-1]))
    bank = c.medoids(t,old['forecast'],center)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for i,(key,p,window,cut,latch,_) in enumerate(a.b.records(m,long,files)):
            np.testing.assert_array_equal(key,old['index'][i])
            if i not in bank:
                continue
            j = report['nearest'][i]
            assert old['index'][j,0]!=key[0]
            f = old['forecast'][i]
            ref = window['ticks'][0]['ref']
            z = w.reflect(hybrids(bank[i][0],bank[j][0]),f,center)
            ticks = np.clip(z[:,10]+60*f[2],3.,32.)
            u = np.vstack([a.practice.t.motion(ref,m.limits,q[:5],eta,q[5:10],np.zeros((1,5)))
                           for q,eta in zip(z,ticks,strict=True)])
            obs = s.D.score(world,sim,cut,latch,u)
            win = obs['legal'].astype(bool)
            stress = np.zeros((len(win),2),bool)
            for k,dz in enumerate((-.001,.001)):
                alt = s.A.shifted(world,cut,dz)
                stress[win,k] = s.D.score(world,sim,alt,latch,u[win])['legal']
            for slot,source_idx in ((0,i),(7,j)):
                h, = np.flatnonzero((d['index']==i)&(d['donor']==source_idx))
                assert win[slot]==d['win'][h,0]
                np.testing.assert_array_equal(stress[slot],d['stress'][h,0])
            rows.append(dict(index=i,donor=j,ticks=ticks,win=win,stress=stress,approach=obs['approach']))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()


if __name__=='__main__':
    run()
