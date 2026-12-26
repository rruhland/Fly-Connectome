"""CL1552. Reissue public center corrections on the original CL1543 native cuts."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import crossing_edit as edit, blade_error_score as study
from . import local_drive_native as baseline
from .blade_error_score import archive, split, local_drive


def trial(t, fork, env, cut, settings, f, tape, dz):
    actors = [edit.Actor(settings,f,tape,s) for s in (0.,1.,-1.)]
    source = t.A.shifted(env[2],cut,dz) if dz else cut
    out,rates,q,steps = fork.evaluate(*env,source,actors)
    a = actors[0]
    k = a.start
    assert min(steps)>k
    assert np.all(q[:,:k+1]==q[:1,:k+1])
    for actor,u,n in zip(actors,rates,steps,strict=True):
        np.testing.assert_array_equal(a.edit,actor.edit)
        expected = tape.copy()
        expected[k:a.stop] += actor.sign*a.edit
        np.testing.assert_array_equal(u[:n],np.clip(expected[:n],-.8,.8))
    n = min(steps)
    if a.predicted is not None:
        assert n-1-k>a.cut['index']
        delivered = edit.describe(q[:,k:min(n,a.stop+1)],f,*settings[1:3],a.cut['index'])
    else:
        delivered = None
        assert np.all(q[:,:n]==q[:1,:n])
    refs = edit.model.prior.references(a.ref,rates[:,k:n],settings[-1])
    record = dict(dz=dz,steps=steps,legal=out['legal'].astype(bool).tolist(),
                  hit=(out['approach'][:,18]==1).tolist(),cut=a.cut,predicted=a.predicted,
                  delivered=delivered,ref_drift=(refs[:,-1]-refs[0,-1]).tolist(),
                  rates=rates.tolist(),q=q.tolist())
    return record,out


def run():
    start = baseline.cpu()
    sys.setrecursionlimit(6500)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    from . import braking_credit as job
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    protocol = edit.ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==edit.LOCK
    panel = study.ROOT/'results.json'
    original = archive.read(panel)
    assert all(archive.digest(k)==v for k,v in original['pins'].items())
    check = {r['game']:r for r in original['rows']}
    practice,_,limits,pose,shift,manifest,sources = split.reverse_split()
    response,_,count = local_drive.acquire(practice,limits)
    settings = response,pose,shift,limits
    modules = (edit,edit.model,edit.model.prior,baseline,study,split,archive,local_drive,
               job,job.test,job.worker,job.cuts,job.cuts.recorder,job.fork,job.engine,
               job.engine.access,job.engine.native,job.engine.native.advance,job.engine.native.advance.a,
               long,t,t.A,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E)
    files = {Path(__file__),panel,protocol,long.C.L.F.CPP,*sources,
             *[Path(m.__file__) for m in modules]}
    train = job.worker.training(files)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    np.testing.assert_array_equal(limits,hand.limits[:,:5])
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for slot in (0,1):
                for cut,key,tape,info,p in job.decisions(slot,files,hand,long,train,False):
                    if info['leg'] != 1:
                        continue
                    prev = check[info['game']]
                    assert prev['id']==info['id']
                    trials = []
                    for i,dz in enumerate((0.,-.001,.001)):
                        rec,out = trial(t,job.fork,(long,sim,arena),cut,settings,key[:6],tape,dz)
                        assert rec['legal'][0]==prev['legal'][i]
                        if not i:
                            side = job.engine.half_table.outcome(out['legal'],out['landing'])
                            job.engine.check(p,1,dict(side=int(side[0]),hit=rec['hit'][0]))
                            assert prev['flag']==(rec['predicted'] is not None)
                            if prev['predicted'] is not None:
                                np.testing.assert_allclose(rec['cut']['mm'],prev['predicted']['mm'],atol=1.e-7)
                        trials.append(rec)
                    rows.append(dict(**info,trials=trials))
                    print(info['id'],trials[0]['legal'],trials[0]['hit'],round(baseline.cpu()-start,2),flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows)==24
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(rows=rows,pins=pins,cpu=baseline.cpu()-start,training=manifest['practice'],intervals=count)
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with (edit.ROOT/'trials.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))


if __name__=='__main__':
    run()
