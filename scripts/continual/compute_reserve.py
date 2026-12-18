"""CL535. Compare visible CPU count with actual shared compute under load."""
import json
import os
from pathlib import Path
from time import process_time
import numpy as np
from . import compact_guard_score as stress
from .compact_guard_score import mp,benchmark,shadow,source,audit

ROOT = Path('artifacts/cl535_compute_reserve')
GROUP = Path('/sys/fs/cgroup')


def counters():
    return {k:int(v) for k,v in (line.split() for line in (GROUP/'cpu.stat').read_text().splitlines())
            if k in ('nr_periods','nr_throttled','throttled_usec')}


def run(n,records):
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus)>=5
    ctx = mp.get_context('fork')
    barrier,done,usage = ctx.Barrier(n+1),ctx.Event(),ctx.Queue()
    workers = [ctx.Process(target=stress.work,args=(cpu,barrier,done,usage)) for cpu in cpus[1:n+1]]
    for child in workers:
        child.start()
    try:
        os.sched_setaffinity(0,{cpus[0]})
        barrier.wait(timeout=60)
        start = counters()
        rows = [benchmark.run(r,True)[1] for _ in range(2) for r in records]
        end = counters()
    finally:
        done.set()
        for child in workers:
            child.join()
        os.sched_setaffinity(0,set(cpus))
    assert all(child.exitcode==0 for child in workers)
    load = [usage.get(timeout=5) for _ in workers]
    margins = np.concatenate([r['slack'] for r in rows])
    times = np.concatenate([r['times'] for r in rows])/1.e6
    stats = dict(workers=n,n=len(times),peak=float(times.max()),p99=float(np.percentile(times,99)),
                 late=int((margins<0).sum()),**{k:end[k]-start[k] for k in end})
    print(stats,flush=True)
    return dict(stats=stats,load=load,rows_ns=rows)


def report():
    start = process_time()
    paths = [source.ROOT/f'online-{s}.json.gz' for s in (0,1,4,5)]
    files = {ROOT/'PROTOCOL.md',Path(__file__),*paths,stress.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (stress,benchmark,benchmark.compact,benchmark.job,audit))
    records = [audit.load(p)[0]['record'] for p in paths]
    blocks = [run(n,records) for n in (4,2,2,4)]
    passed = all(blocks[j]['stats'][k]<blocks[i]['stats'][k] for i,j in ((0,1),(3,2)) for k in ('late','nr_throttled'))
    total = process_time()-start+sum(t for b in blocks for _,_,t in b['load'])
    out = dict(blocks=blocks,cpu=total,passed=passed,quota=(GROUP/'cpu.max').read_text().strip(),
               pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(passed,total)


if __name__=='__main__':
    report()
