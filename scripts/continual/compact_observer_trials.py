"""CL1718. Paired and standalone replay under ordinary GC, with scheduler traces."""
from time import perf_counter_ns,process_time,thread_time_ns
START = perf_counter_ns()
from hashlib import sha256
from io import StringIO
import gzip
import gc
import json
import os
from pathlib import Path
import resource
import subprocess

import numpy as np

from . import compact_observer as fast, nonlinear_recall_trials as trial
from .compact_observer import ROOT
from .nonlinear_recall_trials import old,model,read,digest

OUT = ROOT/'traces.json.gz'


def load():
    assert digest(ROOT/'PROTOCOL.md')==fast.LOCK
    manifest = trial.ROOT/'files.sha256'
    assert digest(manifest)=='21f60d804cd0ffc6d7e2d38b16cb445d5d715e9e35d2ede5e378d1a4877c618d'
    subprocess.run(['sha256sum','-c','--quiet',str(manifest)],check=True)
    data = read(trial.OUT)
    assert all(digest(k)==v for k,v in data['pins'].items())
    raw = old.logs.recorded()
    assert sha256(raw.encode()).hexdigest()==data['git'][old.logs.SOURCE]
    motions = {k:np.array([v[1] for v in tape[:-1]]) for k,tape in old.logs.read(StringIO(raw))}
    prior = json.loads(old.arm_profile.PRIOR.read_bytes())['broad']
    rows = []
    for r,item in zip(data['rows'],old.streams([],raw),strict=True):
        g,kind,i,key,du,q = item
        assert (g,kind,i)==(r['group'],r['kind'],r['index'])
        assert json.loads(json.dumps(key))==r['key']
        writes = motions[key] if kind=='desk' else np.cumsum(du,axis=0)
        rows.append((writes,q-q[0],r['scores']['route']))
    assert len(rows)==270 and sum(len(x[0]) for x in rows)==6126
    return prior,rows


def memory(ref,actor):
    assert list(ref.states)==list(actor.states)
    err = 0.
    for key,(route,m) in ref.states.items():
        state = (route,m.linear.w,m.response.w,m.linear.P,m.response.P,m.loss,m.rows,m.states)
        for a,b in zip(state,actor.states[key],strict=True):
            assert a.shape==b.shape
            err = max(err,float(abs(a-b).max(initial=0.)))
            assert err<=1e-11,(key,a.shape,err)
    return err


def scheduler(fd):
    runtime,wait,slices = map(int,os.pread(fd,128,0).split())
    ru = resource.getrusage(resource.RUSAGE_THREAD)
    return runtime,wait,slices,ru.ru_minflt,ru.ru_majflt,ru.ru_nvcsw,ru.ru_nivcsw


class Trace:
    def __init__(self,fd):
        self.fd = fd
        self.events = []
        self.samples = []

    def monitor(self,phase,info):
        ts = perf_counter_ns()
        if phase=='start':
            self.start = ts
        else:
            self.events.append((self.start-START,ts-START,info['generation'],info['collected']))

    def run(self,actor,writes,q):
        out = []
        for i,y in enumerate(q):
            tail = i==len(writes)
            u = writes[-1 if tail else i]
            before = scheduler(self.fd)
            c = thread_time_ns()
            t = perf_counter_ns()
            if not i:
                actor.reset()
            prediction = actor.tick(u,y)
            if tail:
                info = actor.finish()
            elapsed = perf_counter_ns()-t
            cpu = thread_time_ns()-c
            after = scheduler(self.fd)
            self.samples.append((t-START,elapsed,cpu,*(v-b for b,v in zip(before,after))))
            out.append((prediction['adaptive'],prediction['routed_linear']))
        return np.array(out),info


def trial_pass(fd,actors,rows,order):
    trace = Trace(fd)
    checks = []
    moves = []
    cpu,wall = process_time(),perf_counter_ns()
    gc.callbacks.append(trace.monitor)
    try:
        for j,(writes,q,expected) in enumerate(rows):
            results = {}
            runs = {}
            for k in list(actors)[::(-1 if (j+order)%2 else 1)]:
                runs[k] = len(trace.samples)
                output,info = trace.run(actors[k],writes,q)
                assert info['selected']==expected['selected'] and info['keys']==expected['keys']
                assert info['weights']==expected['weights']
                err = abs(output[:-1]-np.diff(q,axis=0)[:,None,:]).mean(axis=2)/model.gate.STEP
                historical = np.stack([expected['err'],expected['linear']],axis=1)
                error = float(abs(historical-err).max())
                assert error<=1e-11,(k,j,error)
                if k=='reference':
                    assert error==0.
                results[k] = output
            checks.append([error])
            if 'reference' in actors:
                delta = float(abs(results['reference']-results['compact']).max())
                assert delta<=1e-11,(j,delta)
                checks[-1].extend([delta,memory(actors['reference'],actors['compact'])])
            moves.append((len(writes),len(info['keys']),runs))
    finally:
        gc.callbacks.remove(trace.monitor)
    report = dict(samples=trace.samples,events=trace.events,moves=moves,
                  max_errors=np.max(checks,axis=0).tolist(),cpu=process_time()-cpu,
                  wall=(perf_counter_ns()-wall)*1e-9,threads=len(list(Path('/proc/self/task').iterdir())))
    print(order,report['max_errors'],report['cpu'],report['wall'],flush=True)
    return report


def main():
    assert gc.isenabled() and len(os.sched_getaffinity(0))==1
    startup = (perf_counter_ns()-START)*1e-9
    prior,rows = load()
    loaded = (perf_counter_ns()-START)*1e-9-startup
    data = dict(gc_threshold=gc.get_threshold(),startup_s=startup,inputs_s=loaded,
                affinity=sorted(os.sched_getaffinity(0)),numpy=np.__version__,
                python=os.sys.version.split()[0],passes=[],
                schema='offset_ns wall_ns cpu_ns runtime_ns wait_ns slices minor major voluntary involuntary')
    t = perf_counter_ns()
    with fast.kernel() as select,open('/proc/thread-self/schedstat','rb') as f:
        data['compile_and_load_s'] = (perf_counter_ns()-t)*1e-9
        data['construct_ns'] = []
        for i in range(3):
            actors = {}
            if i<2:
                actors['reference'] = model.Bank(prior)
            t = perf_counter_ns()
            actors['compact'] = fast.Compact(prior,select)
            data['construct_ns'].append(perf_counter_ns()-t)
            data['passes'].append(trial_pass(f.fileno(),actors,rows,i))
    data['pins'] = {str(x.resolve().relative_to(Path.cwd())):digest(x) for x in
                    (trial.OUT,ROOT/'PROTOCOL.md',Path(__file__),Path(fast.__file__),Path(fast.__file__).with_suffix('.cpp'))}
    data['cpu'] = process_time()
    data['wall'] = (perf_counter_ns()-START)*1e-9
    with OUT.open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    print(process_time(),flush=True)


if __name__=='__main__':
    main()
