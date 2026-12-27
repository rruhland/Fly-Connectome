"""CL1718. Summarize paired latency and scheduler traces, including all tails."""
import json
from pathlib import Path
import numpy as np

from . import compact_observer_trials as trial
from .compact_observer_trials import ROOT,read,digest

OUT = ROOT/'results.json'
PERIOD = 1e9/30


def copy_cost(rows):
    """Count only chronological array appends and packed copies. Omit model state."""
    sizes = {}
    baseline = compact = baseline_cost = compact_cost = 0
    for row in rows:
        r = row['scores']['route']
        lens = [sizes.get(k,0) for k in r['keys']]
        n = len(r['err'])
        assert max(lens)<=512 and n<=512
        baseline += sum(lens)
        compact += sum(lens)
        for i in range(n+1):
            total = sum(min(x+i,512) for x in lens)
            baseline_cost += total
            compact_cost += sum(lens)+i
            if i:
                baseline += total
                compact += 1
        k = r['selected']
        sizes[k] = min(512,sizes.get(k,0)+n)
        compact += sizes[k]
    return dict(reference_rows=baseline,compact_rows=compact,bytes_per_row=8*3*(13+4),
                reference_distances=baseline_cost,compact_distances=compact_cost)


def summ(samples,idx,details):
    a = samples[idx]
    wall = a[:,1]/1e6
    peak = idx[int(np.argmax(wall))]
    return dict(n=len(a),median_ms=float(np.median(wall)),p99_ms=float(np.percentile(wall,99)),
                max_ms=float(wall.max()),over=int((a[:,1]>PERIOD).sum()),peak=details[peak],
                wall_s=float(a[:,1].sum()*1e-9),cpu_s=float(a[:,2].sum()*1e-9),
                runnable_wait_s=float(a[:,4].sum()*1e-9),runtime_s=float(a[:,3].sum()*1e-9),
                gc_overlap=sum(bool(details[k]['gc_ns']) for k in idx),
                above_10_ms=int((wall>10.).sum()),involuntary=int(a[:,9].sum()))


def observer(data,rows,key):
    samples = np.asarray(data['samples'])
    groups = {k:[] for k in ('all','first_movement','warm','first_output','within','busy','desk','terminal','entire')}
    details = {}
    for j,((n,num,offsets),row) in enumerate(zip(data['moves'],rows,strict=True)):
        assert n==len(row['scores']['route']['err']) and num==len(row['scores']['route']['keys'])
        for i in range(n+1):
            k = offsets[key]+i
            t,d,cpu,runtime,wait,_,minor,major,vol,invol = map(int,samples[k])
            assert d>0 and major>=0
            gc_ns = sum(max(0,min(t+d,end)-max(t,start)) for start,end,_,_ in data['events'])
            details[k] = dict(id=k,movement=j,index=i,n=num,terminal=i==n,wall_ns=d,
                              cpu_ns=cpu,runtime_ns=runtime,wait_ns=wait,gc_ns=gc_ns,
                              minor=minor,major=major,voluntary=vol,involuntary=invol)
            groups['entire'].append(k)
            if i==n:
                groups['terminal'].append(k)
                continue
            groups['all'].append(k)
            groups['first_output' if not i else 'within'].append(k)
            if not j:
                groups['first_movement'].append(k)
            if j>=10:
                groups['warm'].append(k)
            if num>=7:
                groups['busy'].append(k)
            if row['kind']=='desk':
                groups['desk'].append(k)
    info = {name:summ(samples,idx,details) for name,idx in groups.items()}
    info['first_call'] = details[groups['all'][0]]
    info['outliers'] = [details[i] for i in groups['entire'] if samples[i,1]>PERIOD]
    info['longest_gc'] = max(details.values(),key=lambda d:d['gc_ns']) if info['entire']['gc_overlap'] else None
    return info


def analyze(data,rows):
    assert all(digest(k)==v for k,v in data['pins'].items())
    runs = []
    passed = []
    for j,item in enumerate(data['passes']):
        assert max(item['max_errors'])<=1e-11 and item['threads']==1
        actors = tuple(item['moves'][0][2])
        assert len(item['samples'])==6396*len(actors)
        report = {k:observer(item,rows,k) for k in actors}
        if j<2:
            a,b = report['reference'],report['compact']
            speed = [a[g][v]/b[g][v] for g,v in
                     [('all','median_ms'),('all','p99_ms'),('entire','cpu_s'),('entire','wall_s')]]
            passed.append(min(speed[:3])>1)
            report['speed'] = speed
        runs.append(report)
    assert len(runs)==3 and len(passed)==2
    return dict(runs=runs,passed=all(passed),copies=copy_cost(rows))


def main():
    result = analyze(read(trial.OUT),read(trial.trial.OUT)['rows'])
    result['pins'] = {str(x.resolve().relative_to(Path.cwd())):digest(x) for x in (Path(__file__),trial.OUT)}
    with OUT.open('x') as f:
        json.dump(result,f,indent=1,allow_nan=False)
    print(result['passed'],result['copies'])


if __name__=='__main__':
    main()
