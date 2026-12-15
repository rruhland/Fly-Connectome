"""CL270. Reuse CL257 native states to test the same demonstration at joint stops."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import bound_recall as ctrl,range_trials as job
from .range_trials import cap,capture,old,motor,trial,advance,_read,_write,digest

ROOT = Path('artifacts/cl270_bound_recall')


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    ref = job.ROOT/f'trial-{panel}.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',ref,ref.with_suffix('.npz'),motor.BANK,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (ctrl,job,cap,capture,old,motor,motor.path,motor.prior,motor.cam,
                                           trial,trial.stand,advance,advance.a,t,t.A,long))
    assert all(digest(k)==v for k,v in _read(ref)['pins'].items())
    with np.load(ref.with_suffix('.npz')) as f:
        archived = {k:f[k][f['mode']==0] for k in f.files}
    states = old.cuts(files)
    setup = t.L.setup
    core = sorted(os.sched_getaffinity(0))[panel]
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = trial.stand.setup(t)
    player = motor.Motor(False)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for idx,(group,_,g) in enumerate(capture.games(files)):
            if group!=panel:
                continue
            for j,p in enumerate(g['points']):
                for k,w in enumerate(p['windows'][1:],1):
                    i = len(rows)
                    tick,h = cap.index(p,k)
                    lead = w['t']-tick
                    u,src,f = player.choose(h['x'],h['q'],h['ref'])
                    rid,active,y = ctrl.issue(player.params,f,h,lead+32)
                    assert (p['card']['id'],k,rid)==tuple(archived[z][i] for z in ('launch','leg','source'))
                    np.testing.assert_array_equal(y[0],u[:lead+32])
                    np.testing.assert_array_equal(y[0],archived['commands'][i,0,:lead+32])
                    assert src==rid and np.max(abs(y))<=.8
                    unique,restore = np.unique(y,axis=0,return_inverse=True)
                    out = job.branch(t,long,a,sim,body,states[idx,j,k],lead,unique)
                    data = {key:v[restore.reshape(-1)] for key,v in out.items()}
                    np.testing.assert_array_equal(data['award'][0],archived['award'][i,0])
                    np.testing.assert_allclose(data['approach'][0],archived['approach'][i,0],atol=1.e-9,rtol=0.)
                    rows.append(dict(launch=p['card']['id'],leg=k,source=rid,active=active,unique=len(unique),
                         commands=np.pad(y,((0,0),(0,14-lead),(0,0))),**data))
    a.close()
    stock.close()
    assert len(rows)==len(archived['launch'])
    path = ROOT/f'trial-{panel}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(roles=ctrl.ROLES,cpu=process_time()-start,
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(panel,len(rows),process_time()-start,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
