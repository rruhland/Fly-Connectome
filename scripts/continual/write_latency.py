"""CL522. Matched offline inference and adaptation timing, excluding rendering."""
import json
import os
from pathlib import Path
from time import process_time,perf_counter_ns
import numpy as np
from . import clock_transfer as job,clock_controls, transfer_audit as audit
from .scatter import delayed,study

ROOT = Path('artifacts/cl522_write_latency')
SLACK = 1000/15-60


def measure(tape,truth,role):
    motor = delayed.Deferred(job.transform(role,study.build,None,None))
    outputs = []
    times = []
    for t,(x,q) in enumerate(tape):
        before = perf_counter_ns()
        u = motor.step(x,q)
        elapsed = perf_counter_ns()-before
        outputs.append(u)
        if not t%2:
            times.append(elapsed)
    diff = np.flatnonzero((np.array(outputs)!=truth).any(1))
    return times,int(diff[0]) if len(diff) else None


def summarize(ms):
    times = np.concatenate(ms)*1.e-6
    return dict(n=len(times),p50=float(np.median(times)),p99=float(np.percentile(times,99)),
        peak=float(max(times)),over=int((times>SLACK).sum()),first_motion_peak=float(max(m[5] for m in ms)*1.e-6))


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (job,job.job,clock_controls,study,delayed,audit))
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    cpu = process_time()
    records = []
    for root,slots in ((job.ROOT,(0,1,4,5)),(clock_controls.ROOT,(0,4))):
        for i in slots:
            a,b = (root/f'{role}-{i}.json.gz' for role in ('online','frozen'))
            files.update((a,b))
            x,y = audit.load(a)[0],audit.load(b)[0]
            r = x['record']
            tape = [(v,np.array(q)) for v,q,*_ in r['history']]
            truth = np.array(r['tape']['actions'])[:,:5]
            assert np.flatnonzero(truth[1:].any(1))[0]+1==10
            first = audit.inputs(x,y)
            assert first<min(len(tape),len(y['record']['history']))
            records.append((tape,truth,first))
    roles = ('online','frozen')
    rows = []
    for n in range(3):
        for i,(tape,truth,first) in enumerate(records):
            row = dict(repeat=n,case=i,divergence=first)
            for role in roles[::-1] if (i+n)%2 else roles:
                timings,change = measure(tape,truth,role)
                assert change==(None if role=='online' else first)
                row[role] = timings
            rows.append(row)
    summary = {r:summarize([row[r] for row in rows]) for r in roles}
    out = dict(rows_ns=rows,summary=summary,cpu=process_time()-cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(summary,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    report()
