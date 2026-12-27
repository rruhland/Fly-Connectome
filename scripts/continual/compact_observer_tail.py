"""CL1718 post hoc diagnostics. Repeat the same input and instrument compact phases."""
from functools import wraps
import gc
import gzip
import json
import os
from pathlib import Path
from time import perf_counter_ns,process_time

import numpy as np

from . import compact_observer_trials as trial
from .compact_observer_trials import ROOT,fast,read,digest
from .compact_observer_score import PERIOD

OUT = ROOT/'diagnostics.json.gz'
CLOCK = trial.trial.ROOT/'clock.json'


def repeat(data,historical):
    """Compare all limit exceedances to the very same movement and call."""
    records = {}
    for j,item in enumerate(data['passes']):
        for movement,(n,_,starts) in enumerate(item['moves']):
            for k,offset in starts.items():
                for i in range(n+1):
                    sample = item['samples'][offset+i]
                    records.setdefault((k,movement,i),{})[j] = sample
    groups = {}
    for (key,movement,i),runs in records.items():
        for j,x in runs.items():
            if x[1]<=PERIOD:
                continue
            other = [y[1] for k,y in runs.items() if k!=j]
            groups.setdefault(key,[]).append(dict(run=j,movement=movement,index=i,
                                                 ns=x[1],cpu=x[2],wait=x[4],switches=x[9],other_ns=other))
    past = []
    for movement,m in enumerate(historical['rows']):
        for i,ms in enumerate(m['route']['ms']):
            if ms*1e6>PERIOD:
                past.append(dict(movement=movement,index=i,ms=ms,
                                 **{k:[x[1] for x in records[k,movement,i].values()]
                                    for k in ('reference','compact')}))
    return dict(over=groups,prior_over=past)


def phase(name):
    def wrap(fn):
        @wraps(fn)
        def measured(self,*args):
            t = perf_counter_ns()
            result = fn(self,*args)
            self.at[name] += perf_counter_ns()-t
            return result
        return measured
    return wrap


class Profile(fast.Compact):
    """Extra instrumented standalone pass. No modification to acceptance traces."""
    def __init__(self,prior,select):
        self.times = []
        self.at = [0]*5
        self.raw = select
        super().__init__(prior,self.pick)

    @phase(3)
    def pick(self,*args):
        return self.raw(*args)

    reset = phase(0)(fast.Compact.reset)
    observe = phase(1)(fast.Compact.observe)
    neighbors = phase(2)(fast.Compact.neighbors)

    def tick(self,u,q):
        result = super().tick(u,q)
        self.at[2] -= self.at[3]
        self.times.append(self.at)
        self.at = [0]*5
        return result

    def finish(self):
        t = perf_counter_ns()
        result = super().finish()
        self.times[-1][4] = perf_counter_ns()-t
        return result


def analyze(trace,times):
    samples = np.array(trace['samples'])
    assert samples.shape==(6396,10) and trace['max_errors']==[0.]
    durations = np.column_stack([times,samples[:,1]-np.sum(times,axis=1)])
    assert durations.min()>=0
    labels = ('reset','observe','lookup_except_select','select','finish','other')
    peak = int(samples[:,1].argmax())
    idx = samples[:,1]<=PERIOD
    return dict(peak=peak,peak_ns=int(samples[peak,1]),
                over=int((~idx).sum()),threads=trace['threads'],
                phases={name:dict(total_s=float(col.sum()*1.e-9),
                                  under_period_s=float(col[idx].sum()*1.e-9),
                                  peak_ns=int(col[peak]),max_ns=int(col.max()))
                        for name,col in zip(labels,durations.T,strict=True)})


def main():
    assert len(os.sched_getaffinity(0))==1 and gc.isenabled()
    prior,rows = trial.load()
    comparisons = repeat(read(trial.OUT),json.loads(CLOCK.read_bytes()))
    with fast.kernel() as select,open('/proc/thread-self/schedstat','rb') as f:
        actor = Profile(prior,select)
        trace = trial.trial_pass(f.fileno(),dict(compact=actor),rows,3)
    report = analyze(trace,actor.times)
    print(report)
    for k,v in comparisons['over'].items():
        print(k,len(v),max(max(e['other_ns']) for e in v))
    for k in ('reference','compact'):
        print('historical',k,max(max(e[k]) for e in comparisons['prior_over']))
    pins = {str(x.resolve().relative_to(Path.cwd())):digest(x) for x in
            (Path(__file__),CLOCK,trial.OUT,Path(trial.__file__))}
    data = dict(pins=pins,comparisons=comparisons,times=actor.times,trace=trace,report=report,cpu=process_time())
    with OUT.open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    main()
