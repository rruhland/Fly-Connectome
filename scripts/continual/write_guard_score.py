"""CL526. Inject missed motor or transmission deadlines without a connected device."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import write_guard as job,wrist_exchange as source,transfer_audit as audit
from .write_guard import shadow

ROOT = Path('artifacts/cl526_write_guard')
MS = 1_000_000


def inputs(record):
    encoders,pending = [],{}
    for t,(x,q,*_) in enumerate(record['history']):
        if t%2==0:
            stamp = shadow.clock(max(0,t-1))
            ready = stamp+4*MS if t else 0
            encoders.append(dict(sample_ns=stamp,ready_ns=ready,q=record['history'][max(0,t-1)][1]))
        if x is not None:
            stamp = shadow.clock(t-4)
            pending[t] = (stamp+60*MS,stamp,x)
    return dict(start_ns=0,ticks=len(record['history']),encoders=encoders),pending


def evaluate(record):
    data,pending = inputs(record)
    expected = np.array(record['tape']['actions'])[:,:5].copy()
    expected[0] = 0.
    def run(mode='fixed',stall=None,at_write=False):
        observed = []
        def cost(t):
            return (12*MS if mode=='motor' and stall==t else 3*MS,
                    9*MS if mode=='bus' and stall==t else 2*MS)
        def verify(t,u):
            assert t==len(observed)
            np.testing.assert_array_equal(u,expected[t])
            observed.append(t)
        trial = data
        if at_write:
            trial = dict(data,encoders=[dict(r,ready_ns=shadow.clock(2*i)) for i,r in enumerate(data['encoders'])])
        result = job.check(trial,pending,2*MS,cost=None if mode=='measured' else cost,compare=verify)
        assert len(observed)==(len(expected) if result['stop'] is None else result['stop'])
        return result
    normal = run()
    writes = np.flatnonzero(expected[:normal['stop']].any(1))
    faults = [dict(t=int(t),mode=mode,**run(mode,t)) for mode in ('bus','motor') for t in writes[[0,len(writes)//2]]]
    return dict(normal=normal,measured=run('measured'),at_write=run(at_write=True),faults=faults)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (job,job.original,job.guard,job.dated,job.deferred_read,shadow,
                job.queue,job.queue.start,shadow.bus,shadow.snapshot,source,audit))
    prior = json.loads((source.ROOT/'results.json').read_text())
    cases = []
    for j,i in enumerate((0,1,4,5)):
        f = source.ROOT/f'online-{i}.json.gz'
        files.add(f)
        record = audit.load(f)[0]['record']
        z = evaluate(record)
        assert z['normal']['stop']==prior['rows'][j]['stop'] and z['normal']['moves']
        assert z['at_write']['stop']==2 and not z['at_write']['moves']
        assert all(r['stop']==r['t'] and r['reason']=='deadline' for r in z['faults'])
        print(i,z['normal'],z['measured'])
        cases.append(z)
    out = dict(rows=cases,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    print(out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
