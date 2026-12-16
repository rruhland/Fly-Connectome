"""CL386. Compare only the policy call, replaying all public packets."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import numpy as np
from . import fast_consensus as fast,live_consensus as live
from .live_consensus import ROOT as SOURCE,ROLES,digest,_read,_write
from .optical_servo_score import latency

ROOT = Path('artifacts/cl386_fast_consensus')


def run(arm,games,role,policy):
    agent = policy(arm,role)
    records = []
    for i,g in enumerate(games):
        agent.begin((-1,1)[i%2])
        for p in g['points']:
            agent.point()
            for (receipt,x,q,ref),a in zip(p['obs'],p['actions'],strict=True):
                n = len(agent.requests)
                q,ref = np.array(q),np.array(ref)
                start = perf_counter_ns()
                u = agent.step(receipt,x,q,ref)
                stop = perf_counter_ns()
                records.append((stop-start,len(agent.requests)!=n,agent.active))
                if not np.array_equal(a[:5],u) or a[5]!=0.:
                    raise AssertionError((i,len(records),a,u))
        assert g['requests']==agent.requests and g['history']==agent.player.memory.memory.n
    return np.array(records,dtype=int)


def measure(x):
    return dict(all=latency(x[:,0]),cue=latency(x[x[:,1]==1,0]),active=latency(x[x[:,2]==1,0]))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import optical_servo_score as timing
    from threadpoolctl import threadpool_limits
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[-1]
    os.sched_setaffinity(0,{core})
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,Path(timing.__file__),Path(live.__file__),
             Path(fast.__file__),Path(live.ensemble.__file__)}
    arm = body.Arm()
    output = {}
    pooled = {'old':[],'fast':[]}
    with threadpool_limits(1):
        for i,role in enumerate(ROLES):
            path = SOURCE/role/f'live-{i}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            games = d['games']
            impl = [('old',live.player),('fast',fast.player)]
            output[role] = {}
            for k,fn in impl:
                run(arm,games[:1],role,fn)
            for k,fn in impl[::(-1 if i%2 else 1)]:
                x = run(arm,games,role,fn)
                output[role][k] = measure(x)
                pooled[k].append(x)
            np.testing.assert_array_equal(pooled['old'][-1][:,1:],pooled['fast'][-1][:,1:])
            print(role,len(x),flush=True)
    metrics = {k:measure(np.concatenate(x)) for k,x in pooled.items()}
    return dict(cpu=process_time()-start,core=core,roles=output,metrics=metrics,
              passed=metrics['fast']['all']['p99']<metrics['old']['all']['p99'],
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['metrics'],d['passed'],d['cpu'])
