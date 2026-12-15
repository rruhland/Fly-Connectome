"""CL185. Replay original nominal command histories and recover public encoder samples."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import drive_budget as old
from .drive_budget import batch,drive,stand,_read,_write,digest

ROOT = Path('artifacts/cl185_loaded_travel')


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    src = old.ROOT/f'trial-{slot}.npz'
    meta = src.with_suffix('.json')
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    with np.load(src) as f:
        data = dict(f)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    prior,_,files = old.grid.load()
    files.update([src,meta,ROOT/'PROTOCOL.md',Path(__file__)])
    files.update(Path(o.__file__) for o in (t,long,old,drive,old.T,stand,old.grid,old.grid.job))
    row = {tuple(k):i for i,k in enumerate(prior['index'])}
    native = sim.trajectories
    def record(*args,**kwargs):
        out = native(*args,**kwargs)
        captured.append(kwargs['traces'][:,:33,6:11].copy())
        return out
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(sim,'trajectories',record)):
        for key,p,w,c,latch,_ in old.records(slot,m,long,files):
            if not key[-1]:
                continue
            i = row[tuple(key)]
            ids = np.flatnonzero(data['index']==i)
            u = [prior['u'][i,0]]
            tick = w['ticks'][0]
            ref = np.array(tick['ref'])
            for j in ids[1:]:
                q,clock = data['target'][j,7:12],60*data['target'][j,0]
                rate = data['rate'][j]
                if data['role'][j]==1:
                    u.append(old.T.motion(ref,m.limits,q,clock,rate,np.zeros((1,5)))[0])
                else:
                    u.append(old.ramp(ref,m.limits,q[None],np.array([clock]),rate[None])[0])
            captured = []
            u = np.stack(u)
            out,_ = drive.extended(a,sim,c,latch,u)
            np.testing.assert_array_equal(out['approach'],data['approach'][ids])
            np.testing.assert_array_equal(out['legal'],data['outcome'][ids,0])
            trace, = captured
            # TT2160 repurposes trace row zero. Restore the observed opening sample.
            trace[:,0] = tick['q'][:5]
            rows.append(dict(index=data['index'][ids],u=u,q=trace,ref=np.tile(ref[:5],(len(ids),1))))
    a.close()
    stock.close()
    result = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_array_equal(result['index'],data['index'])
    dest = ROOT/f'joints-{slot}.npz'
    np.savez_compressed(dest,limits=m.limits,**result)
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(result['u']),flush=True)


if __name__=='__main__':
    with patch.object(batch,'ROOT',ROOT):
        batch.batch(run,'joints')
