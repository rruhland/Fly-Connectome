"""CL534. Stress a disconnected write rehearsal using competing replay workers."""
import json
from pathlib import Path
import os
from time import process_time
import multiprocessing as mp
from unittest.mock import patch
from . import compact_updates_score as benchmark,compact_guard as job
from .compact_updates_score import suite,audit,source,shadow

ROOT = Path('artifacts/cl534_compact_guard')


def work(cpu,barrier,done,usage):
    start = process_time()
    os.sched_setaffinity(0,{cpu})
    data = [audit.load(source.ROOT/f'online-{i}.json.gz')[0]['record'] for i in (0,1,4,5)]
    barrier.wait(timeout=60)
    i = 0
    while not done.is_set():
        benchmark.run(data[i%4],bool((i//4)%2))
        i += 1
    usage.put((cpu,i,process_time()-start))


def report():
    start = process_time()
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus)>=5
    ctx = mp.get_context('fork')
    barrier,done,usage = ctx.Barrier(5),ctx.Event(),ctx.Queue()
    workers = [ctx.Process(target=work,args=(cpu,barrier,done,usage)) for cpu in cpus[1:5]]
    for child in workers:
        child.start()
    checks = []
    try:
        barrier.wait(timeout=60)
        clean = benchmark.ROOT/'results.json'
        with patch.object(benchmark,'ROOT',ROOT):
            benchmark.report()
        result = json.loads((ROOT/'results.json').read_text())
        with job.install():
            for slot in (0,1,4,5):
                r = audit.load(source.ROOT/f'online-{slot}.json.gz')[0]['record']
                row = suite.evaluate(r)
                assert row['at_write']['moves']==0 and row['at_write']['stop']==2
                assert len(row['faults'])==4 and all(x['stop']==x['t'] and x['reason']=='deadline' for x in row['faults'])
                checks.append(row)
    finally:
        done.set()
        for child in workers:
            child.join()
        os.sched_setaffinity(0,set(cpus))
    assert all(child.exitcode==0 for child in workers)
    load = [usage.get(timeout=5) for _ in workers]
    files = [Path(__file__),Path(job.__file__),clean]
    result['pins'].update({str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    result.update(checks=checks,load=load,cpu=process_time()-start+sum(r[-1] for r in load))
    print([r['measured']['stop'] for r in checks],load,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    report()
