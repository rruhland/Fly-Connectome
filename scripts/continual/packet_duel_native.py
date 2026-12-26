"""CL1576. Score both directly available actions on all eligible native cuts."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time,perf_counter_ns
from unittest.mock import patch

import numpy as np

from . import packet_duel as model, packet_calibration_native as pilot
from .packet_calibration_native import archive

ROOT = model.ROOT


def cases(states,swing,files):
    for slot in range(4):
        for row in states.cases(slot,files):
            i = int(row[0]['index'][0])
            yield (909,914)[i//24],i%24,row
        for row in swing.cases(slot,files):
            yield 1102,int(row[0]['index'][0]),row


def main():
    start = process_time()
    sys.setrecursionlimit(6500)
    from . import stroke_states as states, swing_states as swing
    from . import braking_credit as job, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==model.LOCK
    modules = (pilot,archive,model,model.cal,model.cal.cam,states,swing,states.capture,job,direct,
               direct.memory,direct.practice,job.fork,job.engine,job.engine.access,job.engine.native,
               job.engine.native.advance,job.engine.native.advance.a,long,t,t.A,long.C,long.C.B,
               long.C.L.F,long.P.cache,long.P.E)
    files = {Path(__file__),protocol,long.C.L.F.CPP,*[Path(m.__file__) for m in modules]}
    bank,_,_ = direct.training(files)
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    judge = model.Judge()
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for panel,i,(s,p,tick,j,r,h) in cases(states,swing,files):
                v = r['revision']
                if not j or v['length']<=4:
                    continue
                assert not s['received'] and not s['latch'] and not v['changed']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = np.array(p['obs'][tick][3][:5])
                f = np.array(r['choice']['f'])
                initial = direct.memory.read(bank,f,ref,hand.limits)
                track = [o[1] for o in p['obs'][tick:tick+5]]
                t0 = perf_counter_ns()
                pair = model.evidence(f,track,v['length'])
                if pair is None:
                    revised = initial
                else:
                    judge.read(pair)
                    revised = model.cal.reconcile(initial,direct.memory.read(bank,pair[1],ref,hand.limits))
                ms = (perf_counter_ns()-t0)/1.e6
                batch = np.stack((initial,revised))
                n = min(len(initial),len(p['actions'])-tick,r.get('recovery',tick+46)-tick)
                np.testing.assert_array_equal(initial[:n],np.array(p['actions'][tick:tick+n])[:,:5])
                # Both native paths observe the same horizon. The player sends zero after rate 46.
                horizon = job.engine.native.advance.a.LENGTH
                batch = np.pad(batch,((0,0),(0,horizon-batch.shape[1]),(0,0)))
                with patch.object(job.fork,"H",horizon):
                    result = pilot.evaluate(t,job,(long,sim,arena),cut,batch)
                old = p['placements']['delivered'][j]
                assert result['wins'][0][0]==old['near_landed']
                assert result['hit'][0]==(old['near_contact'] is not None)
                rows.append(dict(panel=panel,game=i,leg=j,id=p['card']['id'],ms=ms,
                                 latest=pair[1].tolist() if pair is not None else None,**result))
                if len(rows)==12:
                    pilot_cpu = process_time()-start
                    print('pilot',pilot_cpu,flush=True)
                    assert pilot_cpu<75.
                if len(rows)%50==0:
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
