"""CL115. Is vertical steering available with the higher direct motor?"""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import lateral
from .lateral import policy,b,p,SHIFTS,_read,_write,digest

ROOT = Path('artifacts/cl115_vertical_drive')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'heights.npz'
OFFSETS = np.array([0.,.04,.08,-.04])


def actions(memory,f,center,limits):
    v,j,target = policy.actions(memory,f,center,limits)
    z = np.tile(memory['strokes'][j],(len(OFFSETS),1))
    delta = np.tile(target-memory['poses'][j],(len(OFFSETS),1))
    delta[:,2] += OFFSETS
    z[:,:5] += np.clip(delta@memory['maps'][j].T,-.32,.32)
    z = policy.w.reflect(z,f,center)
    z[:,:5] = np.clip(z[:,:5],limits[1,:5],limits[2,:5])
    z[:,10] = np.clip(z[:,10]+60*f[2],3.,32.)
    np.testing.assert_allclose(v[1],z[0],rtol=0.,atol=1.e-12)
    z[0] = v[1]
    return z


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    meta = lateral.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    files = {Path(o.__file__) for o in (lateral,b,b.stand,p,policy,policy.w,policy.w.transfer.t,long,s.A,s.D,body)}
    files.update([Path(__file__),PLAN,DATA,lateral.DATA,b.DATA,p.DATA,meta,body.MODEL])
    with np.load(b.DATA) as f,np.load(p.DATA) as g,np.load(lateral.DATA) as h:
        old,d,baseline = dict(f),dict(g),dict(h)
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    memory = policy.encode(arm,d['keys'],d['strokes'])
    world,m,sim,stock = b.stand.setup(s)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for i,(key,pt,window,c,latch,_) in enumerate(b.records(m,long,files)):
            np.testing.assert_array_equal(key,old['index'][i])
            if not d['active'][i]:
                continue
            z = actions(memory,old['forecast'][i],center,m.limits)
            u = policy.motion(window['ticks'][0]['ref'],m.limits,z)
            np.testing.assert_array_equal(u[0],baseline['u'][len(rows),0])
            runs = []
            for dz in SHIFTS:
                cut = s.A.shifted(world,c,dz) if dz else c
                out = s.D.score(world,sim,cut,latch,u)
                runs.append(dict(win=out['legal'].astype(bool),approach=out['approach'],
                                 departure=out['exit'],landing=out['landing']))
            rows.append(dict(index=i,panel=key[0],u=u,values=z,pose=arm.pose(z[:,:5]),
                         **{k:np.stack([r[k] for r in runs]) for k in runs[0]}))
    data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_array_equal(data['index'],baseline['index'])
    np.testing.assert_array_equal(data['win'][:,:,0],baseline['win'][:,:,0])
    np.testing.assert_allclose(data['approach'][:,:,0],baseline['approach'][:,:,0],atol=1.e-10,rtol=0.)
    np.savez_compressed(DATA,**data)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()
    stock.close()


if __name__=='__main__':
    run()
