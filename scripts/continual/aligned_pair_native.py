"""CL1580. Matched original onsets with two direct encodings of the same bank."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time,perf_counter_ns
from unittest.mock import patch

import numpy as np

from . import packet_duel_native as source
from .packet_duel_native import archive

ROOT = Path('artifacts/cl1580_aligned_pair')


def evaluate(t,job,env,cut,batch):
    def actor(tape):
        return lambda j,q,ref:tape[j]
    wins = []
    horizon = job.engine.native.advance.a.LENGTH
    tape = np.pad(batch,((0,0),(0,horizon-batch.shape[1]),(0,0)))
    for dz in (0.,-.001,.001):
        start = t.A.shifted(env[2],cut,dz) if dz else cut
        with patch.object(job.fork,'H',horizon):
            out,u,q,steps = job.fork.evaluate(*env,start,list(map(actor,tape)))
        for k,n in enumerate(steps):
            np.testing.assert_array_equal(tape[k,:n],u[k,:n])
        np.testing.assert_array_equal(q[0,0],q[1,0])
        wins.append(out['legal'].astype(bool).tolist())
        if not dz:
            result = dict(hit=(out['approach'][:,18]==1).tolist(),steps=steps,
                          q=q.tolist(),rates=u.tolist())
    result['wins'] = wins
    return result


def main():
    start = process_time()
    sys.setrecursionlimit(6500)
    from . import stroke_states as states, swing_states as swing
    from . import braking_credit as job, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    modules = (source,archive,states,swing,states.capture,job,direct,direct.memory,
               direct.practice,job.fork,job.engine,job.engine.access,job.engine.native,
               job.engine.native.advance,job.engine.native.advance.a,long,t,t.A,long.C,long.C.B,
               long.C.L.F,long.P.cache,long.P.E)
    files = {Path(__file__),ROOT/'PROTOCOL.md',long.C.L.F.CPP,*[Path(m.__file__) for m in modules]}
    bank,_,_ = direct.training(files)
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for panel,i,(s,p,tick,j,r,h) in source.cases(states,swing,files):
                v = r['revision']
                if v['length']<=4:
                    continue
                assert not s['received'] and not s['latch'] and not v['changed']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = np.array(p['obs'][tick][3][:5])
                f = np.array(r['choice']['f'])
                t0 = perf_counter_ns()
                base = direct.memory.read(bank,f,ref,hand.limits)
                t1 = perf_counter_ns()
                aligned = direct.memory.read(bank,f,ref,hand.limits,'aligned')
                ms = [(t1-t0)/1.e6,(perf_counter_ns()-t1)/1.e6]
                n = min(len(base),len(p['actions'])-tick,r.get('recovery',tick+46)-tick)
                np.testing.assert_array_equal(base[:n],np.array(p['actions'][tick:tick+n])[:,:5])
                result = evaluate(t,job,(long,sim,arena),cut,np.stack((base,aligned)))
                old = p['placements']['delivered'][j]
                assert result['wins'][0][0]==old['near_landed']
                assert result['hit'][0]==(old['near_contact'] is not None)
                rows.append(dict(panel=panel,game=i,leg=j,id=p['card']['id'],ms=ms,**result))
                if len(rows)==12:
                    pilot_cpu = process_time()-start
                    print('pilot',pilot_cpu,flush=True)
                    assert pilot_cpu<75.
                if len(rows)%100==0:
                    print(len(rows),process_time()-start,flush=True)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(rows=rows,pins=pins,cpu=process_time()-start,pilot=pilot_cpu)
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with (ROOT/'trials.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))
    print(len(rows),result['cpu'])


if __name__=='__main__':
    main()
