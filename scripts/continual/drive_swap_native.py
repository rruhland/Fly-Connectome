"""CL1593. Independent matched native reissues of nine direct movements."""
import gzip
import json
import os
from pathlib import Path
from resource import getrusage,RUSAGE_SELF,RUSAGE_CHILDREN
import sys
from time import perf_counter_ns

import numpy as np

from . import aligned_pair_native as pilot, drive_swap as model
from .aligned_pair_native import archive
from .drive_swap import ROOT,ROLES

PRACTICE = {1493:'cl1493_interactive_credit/alternative.npz',1498:'cl1498_impact_speed/expanded.npz'}


def cpu():
    return sum(x.ru_utime+x.ru_stime for x in map(getrusage,(RUSAGE_SELF,RUSAGE_CHILDREN)))


def banks(direct,files):
    bank,excluded,_ = direct.training(files)
    result = {908:bank[1]}
    for arm,source in PRACTICE.items():
        path = ROOT.parent/source
        log = path.with_name('practice.json')
        metadata = archive.read(log)
        files.update((path,log))
        assert all(archive.digest(k)==v for k,v in metadata['pins'].items())
        assert metadata['pins'][str(path)]==archive.digest(path)
        with np.load(path) as data:
            result[arm] = data['coordinates']
        assert metadata['count']==len(bank[0])==2216
    assert all(v.shape==(2216,11) and np.isfinite(v).all() for v in result.values())
    return bank[0],result,excluded


def progress(rows):
    w = np.array([r['wins'] for r in rows])
    faults = ~w[:,0,0]
    saves = faults&w[:,0].any(1)
    stable = faults&w.all(1).any(1)
    return dict(n=len(rows),faults=int(faults.sum()),saves=int(saves.sum()),stable=int(stable.sum()))


def main():
    start = cpu()
    sys.setrecursionlimit(6500)
    from . import stroke_states as states,swing_states as swing
    from . import braking_credit as job,intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    modules = (model,model.motor,pilot,pilot.source,archive,states,swing,states.capture,job,direct,
               direct.practice,job.fork,job.engine,job.engine.access,job.engine.native,
               job.engine.native.advance,job.engine.native.advance.a,long,t,t.A,long.C,long.C.B,
               long.C.L.F,long.P.cache,long.P.E)
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==model.LOCK
    files = {Path(__file__),protocol,long.C.L.F.CPP,*[Path(m.__file__) for m in modules]}
    keys,bank,excluded = banks(direct,files)
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            groups = sorted(pilot.source.cases(states,swing,files),key=lambda x:(x[0],x[1],x[2][3]))
            for panel,i,(s,p,tick,j,r,h) in groups:
                v = r['revision']
                if not j or v['length']<=4:
                    continue
                assert not s['received'] and not s['latch'] and not v['changed']
                assert p['card']['id'] not in excluded
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = np.array(p['obs'][tick][3][:5])
                f = np.array(r['choice']['f'])
                k = len(rows)%len(ROLES)
                t0 = perf_counter_ns()
                single = model.issue(keys,bank,f,ref,hand.limits,ROLES[k])
                t1 = perf_counter_ns()
                codes,batch = model.actions(keys,bank,f,ref,hand.limits)
                ms = [(t1-t0)/1.e6,(perf_counter_ns()-t1)/1.e6]
                np.testing.assert_array_equal(single,batch[k])
                n = min(len(batch[0]),len(p['actions'])-tick,r.get('recovery',tick+46)-tick)
                np.testing.assert_array_equal(batch[0,:n],np.array(p['actions'][tick:tick+n])[:,:5])
                result = pilot.evaluate(t,job,(long,sim,arena),cut,batch)
                old = p['placements']['delivered'][j]
                assert result['wins'][0][0]==old['near_landed']
                assert result['hit'][0]==(old['near_contact'] is not None)
                rows.append(dict(panel=panel,game=i,leg=j,id=p['card']['id'],ms=ms,
                    f=f.tolist(),ref=ref.tolist(),codes=codes.tolist(),**result))
                if len(rows)==2:
                    warm = cpu()-start
                if len(rows)==12:
                    pilot_cpu = cpu()-start
                    projection = pilot_cpu+339*(pilot_cpu-warm)/10
                    print('pilot',pilot_cpu,projection,progress(rows),flush=True)
                    assert projection<490.
                if len(rows)%50==0 or len(rows)==141:
                    print(progress(rows),cpu()-start,flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows)==351
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    with (ROOT/'trials.json.gz').open('xb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0,compresslevel=4) as handle:
            payload = dict(rows=rows,pins=pins,roles=ROLES,pilot=pilot_cpu,projection=projection,cpu=cpu()-start)
            handle.write(json.dumps(payload,separators=(',',':'),allow_nan=False).encode())
    print(progress(rows),cpu()-start)


if __name__=='__main__':
    main()
