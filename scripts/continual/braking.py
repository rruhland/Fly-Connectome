"""CL024. Low wrist drive with independently reversible joint references."""
from pathlib import Path
from time import process_time
import json
import sys

import numpy as np
from .early_recovery import digest
from .response_screen import read

ROOT = Path('artifacts/cl024_braking')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'practice.npz'
N = 14
SIZE = 64


def innovations():
    from scipy.stats import qmc
    from scipy.special import ndtri
    values = qmc.Sobol(15, seed=3142401).random_base2(6)[:62]
    return np.vstack([np.zeros(15),np.clip(ndtri(values),-2.,2.)])


def knots(pose, limits, z):
    _,lo,hi = limits[:,:5]
    side = 1. if pose[0]>0 else -1.
    mirror = np.array([side,1.,1.,1.,side])
    middle = np.broadcast_to(pose,(len(z),5)).copy()
    middle[:,1:3] = lo[1:3]+.017
    middle[:,3] += .09
    middle += mirror*z[:,:5]*[.095,.055,.055,.125,.16]
    approach = mirror*([.038,.045,.045,.064,-.012]+z[:,5:10]*[.032,.034,.034,.040,.035])
    finish = mirror*([.006,.023,.023,.001,0.]+z[:,10:]*[.06,.053,.053,.064,.054])
    return np.clip(np.stack([middle-6*approach,middle,middle+4*finish]),lo,hi)


def motion(ref,limits,pose,eta,z):
    """Three reference knots at estimated impact minus 8, minus 2 and plus 2."""
    stride = limits[0,:5]
    early, mid, end = knots(pose,limits,z)
    current = np.broadcast_to(ref[:5],early.shape).copy()
    out = np.empty((len(z),32,5))
    for t in range(32):
        phase = t+1-eta+2
        goal = mid+(early-mid)*np.clip(-phase/6,0,1)+(end-mid)*np.clip(phase/4,0,1)
        cmd = np.clip((goal-current)/stride,-.8,.8)
        out[:,t] = cmd
        current += cmd*stride
    return out


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s, tt2311_rapid_transfer as audit
    ref = audit.check('carry')
    a,m,sim = s.L.setup(0)
    items = s.cases(m)
    z = innovations()
    records,meta = [],[]
    with s.L.P.T.course(a),s.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,c,latch,initial,pose,eta,base,key,_) in enumerate(items):
            assert r['prefix']==ref['prefix'][i]
            np.testing.assert_allclose(key,ref['keys'][i])
            np.testing.assert_allclose(base,ref['z'][i])
            ramp = s.P.T.motion(initial,m.limits,pose,eta,np.vstack([base,z[:,:10]]))
            brake = motion(initial,np.asarray(m.limits),pose,eta,z)
            tapes = np.concatenate([ramp,brake])
            assert tapes.shape == (2*SIZE-1,32,5) and np.max(np.abs(tapes)) <= .8
            obs,twist = s.C.trial(a,sim,c,latch,tapes)
            win = obs['legal'].astype(bool)
            np.testing.assert_allclose(obs['approach'][0],ref['approach'][i,0],atol=1.e-8,rtol=0)
            assert win[0]==ref['legal'][i,0]
            stress = np.zeros((len(win),2),bool)
            if win.any():
                for j,dz in enumerate((-.001,.001)):
                    stress[win,j] = s.D.score(a,sim,s.A.shifted(a,c,dz),latch,tapes[win])['legal']
            np.testing.assert_array_equal(stress[0],ref['shifts'][i,0])
            records.append(dict(win=win,stress=stress,motion=twist,approach=obs['approach'],
                                departure=obs['exit'],pose=pose,eta=eta,ref=initial,base=base,
                                changes=np.linalg.norm((brake-ramp[1:]).reshape(SIZE-1,-1),axis=1)))
            meta.append(dict(prefix=r['prefix'],panel=r['panel'],launch=r['launch'],leg=r['leg'],
                             fast=r['onset'][4]<=-4.))
            print(i,r['launch'],round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]},
                        z=z,limits=m.limits)
    files = (DATA,PLAN,s.ROOT/'carry.npz',s.P.F.BANK,Path(__file__),Path(s.C.__file__),
             Path(s.P.T.__file__),Path('artifacts/tt2361_gap_audit/summary.json'))
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(rows=meta,pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
