"""CL235. Experience two torque limits in practice without any delivery delays."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import drive_switch as job
from .drive_switch import native,motor,cap,stand,advance,digest,_read,_write

ROOT = Path('artifacts/cl235_drive_observer')


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2160_deep_contact as view
    start = process_time()
    d,b,m,files = native.old.load()
    files.update([motor.BANK,ROOT/'PROTOCOL.md',Path(__file__),Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (native,native.old,native.practice,native.trial,job,motor,motor.cam,
         motor.path,native.history.trial,stand,cap.cap,advance,advance.a,t,t.A,long,view))
    prior = native.checked(native.ROOT/f'trial-{slot}.npz',files)
    model = motor.Motor()
    paths = native.bank(files,model)
    states = native.trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,moves,meta in native.training(b,m,model,paths,files):
            if i%4!=slot:
                continue
            pad = b['start_pad'][i]
            j = 14-b['lead'][i]
            u = np.concatenate((m['u'][i,0,pad:j],moves[0,:46-j]))
            s = states[i]
            r = np.vstack((s['ref'][:5],job.references(u[:22],s['ref'],body.limits)))
            frames,won = [],[]
            for gain in (1.,.70):
                with job.scale(sim,gain):
                    q,out = native.execute(a,sim,long,body,s,14-pad,u[None])
                q[0,0] = s['q'][:5]
                frames.append(q[0,:23])
                won.append(out['legal'][0])
            k, = np.flatnonzero(prior['index']==i)
            np.testing.assert_array_equal(prior['meta'][k],meta)
            assert prior['won'][k,0]==won[0]
            np.testing.assert_array_equal(frames[0][j-pad+1:j-pad+8],prior['q'][k,0,1:8])
            rows.append(dict(index=i,launch=b['launch'][i],ref=r,q=frames,won=won))
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
