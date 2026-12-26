"""CL1605. Matched native approaches to closer public targets."""
import gzip
import json
import os
from pathlib import Path
from resource import getrusage,RUSAGE_SELF,RUSAGE_CHILDREN
import sys
from time import perf_counter_ns

import numpy as np

from . import aligned_pair_native as pilot, rim_target as model
from .aligned_pair_native import archive
from .rim_target import ROOT,ROLES


def cpu():
    return sum(x.ru_utime+x.ru_stime for x in map(getrusage,(RUSAGE_SELF,RUSAGE_CHILDREN)))


def progress(rows):
    w = np.array([np.broadcast_to(r['wins'],(3,len(ROLES))) for r in rows])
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
    from scripts.experimental import tt1065_rotary_transfer as body
    modules = (model,body,model.flight,model.motor,pilot,pilot.source,archive,states,swing,states.capture,job,direct,
               direct.practice,job.fork,job.engine,job.engine.access,job.engine.native,
               job.engine.native.advance,job.engine.native.advance.a,long,t,t.A,long.C,long.C.B,
               long.C.L.F,long.P.cache,long.P.E)
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==model.LOCK
    files = {Path(__file__),protocol,long.C.L.F.CPP,*[Path(m.__file__) for m in modules]}
    files.update((body.MODEL,job.engine.forecast.optics.gap.DATA))
    bank,excluded,_ = direct.training(files)
    arm,shift = body.Arm(),job.engine.load_shift()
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
                t0 = perf_counter_ns()
                single = model.issue(bank,arm,shift,f,ref,hand.limits,'coupled')
                ms = (perf_counter_ns()-t0)/1.e6
                info = model.inputs(bank,arm,shift,f,ref,hand.limits)
                radius = float(np.linalg.norm(info[-1][0]))
                codes = np.stack([model.proposed(info,k) for k in ROLES]) if radius>.055 else info[0][None]
                batch = np.stack([model.motor.decode(c,60*f[2],ref,hand.limits) for c in codes])
                np.testing.assert_array_equal(single,batch[-1 if len(batch)==1 else 1])
                n = min(len(batch[0]),len(p['actions'])-tick,r.get('recovery',tick+46)-tick)
                np.testing.assert_array_equal(batch[0,:n],np.array(p['actions'][tick:tick+n])[:,:5])
                if len(batch)==1:
                    pair = np.repeat(batch,2,axis=0)
                    result = pilot.evaluate(t,job,(long,sim,arena),cut,pair)
                    for k in ('steps','hit','q','rates'):
                        assert result[k][0]==result[k][1]
                        result[k] = result[k][:1]
                    assert all(w[0]==w[1] for w in result['wins'])
                    result['wins'] = [w[:1] for w in result['wins']]
                else:
                    result = pilot.evaluate(t,job,(long,sim,arena),cut,batch)
                old = p['placements']['delivered'][j]
                assert result['wins'][0][0]==old['near_landed']
                assert result['hit'][0]==(old['near_contact'] is not None)
                rows.append(dict(panel=panel,game=i,leg=j,id=p['card']['id'],ms=ms,
                    radius=radius,f=f.tolist(),ref=ref.tolist(),codes=codes.tolist(),**result))
                if len(rows)==2:
                    warm = cpu()-start
                if len(rows)==12:
                    pilot_cpu = cpu()-start
                    projection = pilot_cpu+339*(pilot_cpu-warm)/10
                    print('pilot',pilot_cpu,projection,progress(rows),flush=True)
                    assert projection<640.
                if len(rows)%50==0 or len(rows) in (141,242):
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
