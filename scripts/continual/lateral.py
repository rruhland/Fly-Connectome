"""CL114. Hold the optical key fixed and project in the blade's coordinates."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import contact_band as source
from .contact_band import policy,b,p,SHIFTS,_read,_write,digest

ROOT = Path('artifacts/cl114_lateral')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'aligned.npz'
original = policy.features


def aligned(keys,depth):
    plane,x = original(keys,depth)
    plane[:,0] *= -1
    return plane,x


def practice(keys,poses,launch):
    errors = []
    for i,key in enumerate(keys):
        other = launch!=launch[i]
        model = policy.fit(keys[other],poses[other])
        errors.append(policy.predict(model,key,poses[i,1])-poses[i])
    return np.stack(errors)


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    meta = source.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    files = {Path(o.__file__) for o in (source,b,b.stand,p,policy,policy.w,policy.w.transfer.t,long,s.A,s.D,body)}
    files.update([Path(__file__),PLAN,DATA,source.DATA,b.DATA,p.DATA,meta,body.MODEL])
    with np.load(b.DATA) as f,np.load(p.DATA) as g,np.load(source.DATA) as h:
        old,d,baseline = dict(f),dict(g),dict(h)
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    keys,strokes = d['keys'],d['strokes']
    memory = policy.encode(arm,keys,strokes)
    before = practice(keys,memory['poses'],d['launch'])
    with patch.object(policy,'features',aligned):
        repair = policy.encode(arm,keys,strokes)
        after = practice(keys,memory['poses'],d['launch'])
    np.testing.assert_allclose(before[:,1:],after[:,1:],atol=1.e-12)
    world,m,sim,stock = b.stand.setup(s)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for i,(key,pt,window,c,latch,_) in enumerate(b.records(m,long,files)):
            np.testing.assert_array_equal(key,old['index'][i])
            if not d['active'][i]:
                continue
            f = old['forecast'][i]
            v,j,target = policy.actions(memory,f,center,m.limits)
            np.testing.assert_array_equal(v,d['values'][i])
            with patch.object(policy,'features',aligned):
                z,k,desired = policy.actions(repair,f,center,m.limits)
            assert j==k
            np.testing.assert_array_equal(target[1:],desired[1:])
            np.testing.assert_array_equal(v[:,5:],z[:,5:])
            u = policy.motion(window['ticks'][0]['ref'],m.limits,np.stack([v[1],z[1]]))
            runs = []
            for dz in SHIFTS:
                cut = s.A.shifted(world,c,dz) if dz else c
                out = s.D.score(world,sim,cut,latch,u)
                runs.append(dict(win=out['legal'].astype(bool),approach=out['approach'],
                                 departure=out['exit'],landing=out['landing']))
            rows.append(dict(index=i,panel=key[0],shift=desired[0]-target[0],u=u,
                        **{k:np.stack([r[k] for r in runs]) for k in runs[0]}))
    data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_array_equal(data['index'],baseline['index'])
    np.testing.assert_array_equal(data['win'][:,:,0],baseline['win'][:,:,2])
    np.testing.assert_allclose(data['approach'][:,:,0],baseline['approach'][:,:,2],atol=1.e-10,rtol=0.)
    np.savez_compressed(DATA,before=before,after=after,**data)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()
    stock.close()


if __name__=='__main__':
    run()
