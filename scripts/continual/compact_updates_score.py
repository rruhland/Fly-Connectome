"""CL533. Offline benchmark with the identical CL526 expiration and motor inputs."""
from pathlib import Path
from time import perf_counter_ns,process_time
from unittest.mock import patch
import os
import json
import numpy as np
from . import compact_updates as compact,write_guard_score as suite
from .write_guard_score import shadow,job,audit,source,MS

ROOT = Path('artifacts/cl533_compact_updates')


def run(record,fast):
    data,pending = suite.inputs(record)
    ref = np.array(record['tape']['actions'])[:,:5].copy()
    ref[0] = 0.
    bus = shadow.snapshot.restore(slow=True)
    if fast:
        bus.player.model = compact.Compact.from_prior(bus.player.model)
    stamps = []
    def clock():
        stamps.append(perf_counter_ns())
        return stamps[-1]
    outputs = []
    with patch.object(shadow.snapshot,'restore',lambda slow:bus),patch.object(job,'perf_counter_ns',clock):
        result = job.check(data,pending,2*MS,cost=lambda t:(3*MS,2*MS),compare=lambda t,u:outputs.append(u))
    assert result['reason'] in (None,'expired')
    assert len(outputs)==(result['stop'] or len(ref))
    np.testing.assert_array_equal(outputs,ref[:len(outputs)])
    elapsed = np.diff(np.asarray(stamps).reshape(-1,2),axis=1).ravel()
    assert len(elapsed)==len(outputs)
    times,margins = [],[]
    for t in range(2,len(outputs),2):
        start = data['encoders'][t//2]['ready_ns']
        finish = pending[t][0] if t in pending else 0
        times.append(int(elapsed[t]))
        margins.append(job.slack(shadow.clock(t),start,finish,times[-1],2*MS))
    return bus.player.model,dict(times=times,slack=margins,stop=result['stop'])


def report():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    files = {Path(__file__),ROOT/'PROTOCOL.md',shadow.snapshot.ROOT/'table.npz'}
    files.update(Path(m.__file__) for m in (shadow,shadow.snapshot,shadow.snapshot.achieved_motion,
                  job,job.dated,suite,compact,audit,shadow.bus,job.deferred_read,job.guard))
    start = process_time()
    rows = []
    roles = ('prior','compact')
    for repeat in range(5):
        for i,slot in enumerate((0,1,4,5)):
            path = source.ROOT/f'online-{slot}.json.gz'
            files.add(path)
            record = audit.load(path)[0]['record']
            row = dict(slot=slot,repeat=repeat)
            models = []
            for role in roles[::1 if (i+repeat)%2==0 else -1]:
                model,row[role] = run(record,role=='compact')
                models.append(model)
            a,b = models
            for field in ('previous','state','recent','gram','target','n'):
                np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
            assert row['prior']['stop']==row['compact']['stop']
            rows.append(row)
    summary = {}
    for role in roles:
        times = np.concatenate([r[role]['times'] for r in rows])/MS
        margins = np.concatenate([r[role]['slack'] for r in rows])/MS
        summary[role] = dict(n=len(times),median=float(np.median(times)),p99=float(np.percentile(times,99)),
              peak=float(times.max()),late=int((margins<0).sum()),worst=float(margins.min()))
    a,b = [summary[r] for r in roles]
    passed = b['median']<=.8*a['median'] and b['p99']<a['p99']
    out = dict(rows_ns=rows,summary=summary,passed=passed,cpu=process_time()-start,
       pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    print(summary,passed,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    report()
