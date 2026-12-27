"""CL1685. Chronological audit of existing optical data only."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import time
from resource import RUSAGE_CHILDREN, getrusage

from . import desk_rise as obs, grant_clock

ROOT = Path('artifacts/cl1685_desk_rise')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'b3329109ca0f3547effce9b72a1e8010bb865f85e0c988d583e06fc4eb16b6e6'
DESK = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/'
AXES = ('elbow','wrist','shoulder','joint')
DELAYS = (10.,40.,70.,86.64)


def cpu():
    child = getrusage(RUSAGE_CHILDREN)
    return time.process_time()+child.ru_utime+child.ru_stime


def groups(name, archive):
    key = DESK+name+'.csv'
    b = subprocess.check_output(['git','show',key])
    archive[key] = sha256(b).hexdigest()
    out = {}
    for row in csv.DictReader(b.decode().splitlines()):
        out.setdefault(int(row['id']),[]).append(row)
    return out


def response(attempt):
    out = {k:int(attempt[k+'_ms']) if attempt[k+'_ms'] else None for k in AXES[:3]}
    out['joint'] = max(out.values()) if all(out.values()) else None
    return out


def records():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    archive = {}
    camera = groups('optical',archive)
    logs = groups('readings',archive)
    attempts = groups('attempts',archive)
    assert list(camera)==list(range(51,59)) and list(logs)==list(attempts)==list(range(41,59))
    assert sum(len(x) for x in camera.values())==225
    assert all(len(v)==1 and int(v[0]['build'])==(7 if i<51 else 8) for i,v in attempts.items())
    earlier = [response(attempts[i][0]) for i in range(41,51)]
    bench = {k:[r[k] for r in earlier if r[k] is not None] for k in AXES}
    cases = []
    for i, stream in camera.items():
        frames = [obs.mark(j,x) for j,x in enumerate(stream)]
        readings = [(float(x['read_ms']),float(x['lift_mm'])) for x in logs[i]]
        assert readings[0][0]==0 and all(a[0]<b[0] for a,b in zip(readings,readings[1:]))
        cases.append((i,frames,readings,response(attempts[i][0])))
    return archive,bench,cases


def stage(marks):
    a,b,p,q = marks
    return dict(stamps=[t.stamp for t in marks],reads=[t.read for t in marks],
                slots=[t.slot for t in marks],wrist=[t.wrist for t in marks],
                gaps=[t.gap for t in marks],wrist_pair=p.wrist and q.wrist,
                ascending=q.gap>p.gap,pre_gap=b.stamp-a.stamp,
                consecutive=a.slot+1==b.slot and b.slot+1==p.slot and p.slot+1==q.slot,
                after=b.slot+1==p.slot and p.slot+1==q.slot)


def timing(read, target, motion):
    available = [target-d-read for d in DELAYS]
    completed = [sum(read<t<target-d for t,_ in motion) for d in DELAYS]
    return dict(read=read,left=available,further=completed)


def spread(predictions, target, weights):
    p = [x for x in predictions if x is not None]
    w = [x for x in weights if x is not None]
    assert len(predictions)==len(weights)==486
    return dict(valid=len(p),earliest=min(p),latest=max(p),width=max(p)-min(p),
                within=sum(abs(x-target)<=obs.TICK for x in p),
                ratioMin=min(w),ratioMax=max(w),ratioValid=len(w),weak=sum(x<=.71 for x in w))


def evaluate(cases):
    memory = obs.Correction()
    rows = []
    for i, frames, motion, response_lag in cases:
        estimate = obs.estimate(frames,motion)
        marks = list(obs.cues(frames))[-1]
        raw = list(obs.cues(frames,False))[-1]
        assert len(marks)==len(raw)==4
        first = obs.activated(frames)[-1]
        forecasts, weights = obs.stresses(marks,motion,first)
        correction = memory.read(estimate['two'])
        estimate['carry'],estimate['reverse'] = correction
        # Labels and future-motion facts only from here on.
        labels, retained = [obs.labels(frames,keep) for keep in (False, True)]
        target = labels[1][0]
        assert retained[0][0]==marks[1].stamp and labels[0][0]==raw[1].stamp
        assert marks[3].read<target
        timeline = dict(grant=0.,low=marks[1].read,one=marks[2].read,two=marks[3].read,
                        rawOne=raw[2].read,rawTwo=raw[3].read)
        clocks = {k:timing(t,target,motion) for k,t in timeline.items()}
        row = dict(id=i,labels=labels,retained=retained,history=memory.n,activeLag=response_lag,
                   approvedByStart=len(obs.activated(frames)), accepted=stage(marks),raw=stage(raw),
                   forecasts=estimate,timing=clocks,range=spread(forecasts,target,weights))
        rows.append(row)
        memory.finish(estimate['two'],retained,motion[-1][0])
    return rows


def accuracy(rows):
    out = {}
    for k in rows[0]['forecasts']:
        if k=='ratio':
            continue
        delta = [r['forecasts'][k]-r['labels'][1][0] for r in rows]
        out[k] = dict(mae=mean(map(abs,delta)),bias=mean(delta),
                      tick=sum(abs(x)<=obs.TICK for x in delta),error=delta)
    return out


def summarize(rows,bench):
    times = {}
    prior = {k:median(v) for k,v in bench.items()}
    for key in rows[0]['timing']:
        stage_info = [r['timing'][key] for r in rows]
        left = list(zip(*(a['left'] for a in stage_info),strict=True))
        times[key] = dict(medianRead=median(a['read'] for a in stage_info),
                          medianLeft=list(map(median,left)),
                          supports={k:[sum(x>=prior[k] for x in group) for group in left] for k in AXES},
                          own={k:[sum(r['activeLag'][k] is not None and x>=r['activeLag'][k]
                                      for r,x in zip(rows,group,strict=True)) for group in left] for k in AXES},
                          atLeastTwo=[sum(a['further'][i]>=2 for a in stage_info) for i in range(len(left))])
    coverage = dict(incoming=sum(r['approvedByStart']>=2 for r in rows),
            consecutive=sum(r['accepted']['consecutive'] for r in rows),
            post=sum(r['accepted']['after'] for r in rows),
            positive=sum(r['accepted']['ascending'] for r in rows),
            paired=sum(r['accepted']['wrist_pair'] for r in rows),
            ratioWeak=sum(r['forecasts']['ratio']<=.71 for r in rows),
            weakAll=sum(r['range']['weak']==486 for r in rows),
            bothBands=sum(0<r['range']['weak']<r['range']['ratioValid'] for r in rows),
            robust=sum(r['range']['within']==486 for r in rows))
    return dict(coverage=coverage,thresholds=prior,windows=times,
                forecasts=accuracy(rows),later=accuracy(rows[1:]),
                retained=accuracy([r for r in rows if len(r['retained'])==2]))


def main():
    archive,bench,cases = records()
    rows = evaluate(cases)
    summary = summarize(rows,bench)
    files = [Path(__file__),Path(obs.__file__),Path(grant_clock.__file__),PLAN]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    data = dict(rows=rows,delay=DELAYS,bench=bench,summary=summary,
                archive=archive,pins=pins,cpu=cpu())
    print(summary['coverage'],summary['thresholds'])
    for key,a in summary['windows'].items():
        print(key,a['medianLeft'],a['supports'])
    for case in ('forecasts','later','retained'):
        print(case,{k:round(v['mae'],2) for k,v in summary[case].items()})
    for r in rows:
        print(r['id'],r['timing']['two']['left'],r['range'])
    with (ROOT/'results.json').open('x') as out:
        json.dump(data,out,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
