"""CL1565. Transfer on 25 other historical approaches in the native evaluator."""
import gzip
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import optical_uncertainty_schedule as source, packet_calibration_native as pilot
from .optical_uncertainty_schedule import rule,archive


def cases(states,swing,files):
    for row in states.cases(files):
        yield 930,row
    for slot in range(4):
        for row in swing.cases(slot,files):
            if row[4]['revision']['length']<=4:
                yield 1102,row


def main():
    start = process_time()
    sys.setrecursionlimit(6500)
    from . import optical_uncertainty_states as states, swing_states as swing
    from . import braking_credit as job, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    modules = (pilot,source,states,swing,states.capture,job,direct,direct.memory,direct.practice,
               job.fork,job.engine,job.engine.access,job.engine.native,job.engine.native.advance,
               job.engine.native.advance.a,long,t,t.A,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E)
    files = {Path(__file__),long.C.L.F.CPP,*[Path(m.__file__) for m in modules]}
    plan = source.schedules({930:states.TAPE,1102:swing.TAPE},files)
    bank,_,_ = direct.training(files)
    import os
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    names = rule.MODES[:4]
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for panel,(s,p,tick,j,r,h) in cases(states,swing,files):
                i = int(s['index'][0])
                entry = plan[panel].pop((i,j))
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = np.array(p['obs'][tick][3][:5])
                # Same CL908 motor family as the CL909 original.
                batch = pilot.commands(None,bank,None,direct.memory,hand.limits,909,r,ref,
                                       [entry['forecasts'][k] for k in names])
                n = min(len(batch[0]),len(p['actions'])-tick,r.get('recovery',tick+46)-tick)
                np.testing.assert_array_equal(batch[0,:n],np.array(p['actions'][tick:tick+n])[:,:5])
                result = pilot.evaluate(t,job,(long,sim,arena),cut,batch)
                original = p['placements']['delivered'][j]
                assert result['wins'][0][0]==original['near_landed']
                assert result['hit'][0]==(original['near_contact'] is not None)
                rows.append(dict(panel=panel,game=i,leg=j,id=p['card']['id'],**entry,**result))
                print(panel,i,j,result['wins'][0],flush=True)
    finally:
        arena.close()
        stock.close()
    assert not any(plan.values()) and len(rows)==25
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(rows=rows,pins=pins,cpu=process_time()-start,roles=names)
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with (rule.ROOT/'transfer.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))


if __name__=='__main__':
    main()
