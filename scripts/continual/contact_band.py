"""CL082. Keep commands fixed across vertical displacements after observation."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import face_trials as p
from .face_trials import b,policy,_read,_write,digest

ROOT = Path('artifacts/cl082_contact_band')
DATA = ROOT/'perturb.npz'
PLAN = ROOT/'PROTOCOL.md'
SHIFTS = np.arange(-4,5)*.00025
ROLES = p.ROLES[:3]


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    meta = p.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    files = {Path(o.__file__) for o in (b,b.stand,p,policy,policy.w.transfer.t,long,s.A,s.D)}
    files.update([Path(__file__),PLAN,DATA,b.DATA,p.DATA,meta])
    with np.load(b.DATA) as f,np.load(p.DATA) as g:
        old,d = dict(f),dict(g)
    affinity = os.sched_getaffinity(0)
    world,m,sim,_ = b.stand.setup(s)
    os.sched_setaffinity(0,affinity)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for i,(key,pt,window,c,latch,_) in enumerate(b.records(m,long,files)):
            np.testing.assert_array_equal(key,old['index'][i])
            if not d['active'][i]:
                continue
            ref = window['ticks'][0]['ref']
            u = np.vstack([old['u'][i:i+1],policy.motion(ref,m.limits,d['values'][i,:2])])
            runs = []
            for dz in SHIFTS:
                cut = s.A.shifted(world,c,dz) if dz else c
                out = s.D.score(world,sim,cut,latch,u)
                runs.append(dict(win=out['legal'].astype(bool),approach=out['approach'],
                                 departure=out['exit'],landing=out['landing']))
            rows.append(dict(index=i,**{k:np.stack([r[k] for r in runs]) for k in runs[0]}))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()


if __name__=='__main__':
    run()
