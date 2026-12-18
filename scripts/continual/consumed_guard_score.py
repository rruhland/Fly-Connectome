"""CL551. Regression for a packet which finished before its assigned write."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch
import numpy as np
from . import consumed_guard as job,write_guard_score as suite
from .write_guard_score import shadow,audit,source,MS

ROOT = Path('artifacts/cl551_consumed_guard')


def example(check=job.check,*,current=False,stamp=66*MS,move=10):
    data = dict(start_ns=0,ticks=14,encoders=[])
    for i in range(7):
        ready = shadow.clock(max(0,2*i-1))
        data['encoders'].append(dict(sample_ns=ready,ready_ns=ready,q=[.01]*5))
    pending = {8:(120*MS,stamp,np.zeros(6)),12:(160*MS,134*MS,np.zeros(6))}
    if current:
        pending[10] = (150*MS,100*MS,np.zeros(6))
    steps,seen = [],[]
    def motor(self,x,q):
        i = len(steps)
        steps.append(i)
        return np.ones(5)*.01 if i==move else np.zeros(5)
    with patch.object(job.deferred_read.Deferred,'step',motor):
        result = check(data,pending,2*MS,cost=lambda t:(MS,2*MS),compare=lambda t,u:seen.append(t))
    return dict(result,steps=steps,seen=seen)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.ROOT/'results.json',
             Path('tests/test_consumed_guard.py')}
    files.update(Path(m.__file__) for m in (suite,suite.job,job,job.original,job.guard,job.dated,
        job.deferred_read,shadow,job.queue,job.queue.start,shadow.bus,shadow.snapshot,source,audit,
        job.compact_guard,job.compact_guard.compact))
    old = example(suite.job.check)
    new = example()
    control = example(current=True)
    assert old['first']==control['first']==10
    assert new['reason']=='stale_at_use' and new['stop']==10 and not new['moves']
    assert new['seen']==new['steps']==list(range(10))
    cases = []
    with patch.object(suite,'job',job):
        for i in (0,1,4,5):
            f = source.ROOT/f'online-{i}.json.gz'
            files.add(f)
            record = audit.load(f)[0]['record']
            v = suite.evaluate(record)
            assert v['normal']['moves'] and v['at_write']['stop']==2
            assert all(r['stop']==r['t'] and r['reason']=='deadline' for r in v['faults'])
            print(i,v['normal'],v['measured'])
            cases.append(v)
    d = dict(old=old,new=new,control=control,rows=cases,cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
