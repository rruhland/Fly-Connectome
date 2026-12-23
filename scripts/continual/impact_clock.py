"""CL733. Estimate crossing-time correction from already measured angles."""
from hashlib import sha256
from statistics import mean,median
from pathlib import Path
import json
import subprocess
from . import drift_views as study
from .drift_views_score import measurements

ROOT=Path('artifacts/cl733_impact_clock')


def prepare(row):
    trace=row['trace']
    value=measurements(row).get('tilt')
    j=next((i for i,t in enumerate(trace) if t['effect']['n']==2),None)
    if j is None or len(row['contacts'])<3:
        return None,None
    at=trace[j]['i']/30
    second=trace[j-1]['effect']['request']['time']
    third=trace[j]['effect']['request']['time']
    assert value is None or value['at']==at
    ref=row['contacts']
    body=dict(trace=[dict(i=t['i'],measured=t['measured']) for t in trace[:j+1]],
              at=at,time=second,tilt=value['value'] if value else None)
    return body,dict(seed=row['seed'],mode=row['mode'],at=at,
                     lead=1000*(ref[2]['time']-at),
                     second=1000*(second-.5-ref[1]['time']),
                     third=1000*(third-.5-ref[2]['time']))


def score(d):
    change=1000*d['fit']['shift'] if d['fit'] and d['lead']>0 else 0.
    for key in ('second','third'):
        d[key+'_abs']={k:abs(d[key]-v) for k,v in
                       dict(nominal=0.,ten=10.,twenty=20.,online=change,opposite=-change).items()}
    d['shift_ms']=change


def summary(g):
    def error(key):
        return {m:mean(d[key][m] for d in g) for m in g[0][key]}
    return dict(n=len(g),available=sum(d['fit'] is not None and d['lead']>0 for d in g),
                lead=median(d['lead'] for d in g),shift=median(d['shift_ms'] for d in g),
                second=error('second_abs'),third=error('third_abs'),
                worst=max(g,key=lambda d:d['third_abs']['online'])['seed'])


def main():
    paths=[study.ROOT/f'part-{i}.json.gz' for i in range(4)]
    data,inputs,absent=[],[],[]
    for p in paths:
        for row in study.play.read(p):
            sample,d=prepare(row)
            if sample is None:
                absent.append([row['seed'],row['mode']])
            else:
                inputs.append(sample)
                data.append(d)
    fits=json.loads(subprocess.check_output(['node','scripts/continual/impact_clock.cjs'],
                                            input=json.dumps(inputs).encode()))
    for d,fit in zip(data,fits,strict=True):
        d['fit']=fit
        score(d)
    scores={k:summary([r for r in data if k=='all' or r['mode']==k]) for k in (*study.MODES,'all')}
    for k,s in scores.items():
        print(k,s)
    seeds=sorted({d['seed'] for d in data})
    gains={}
    for control in ('nominal','ten'):
        gain=[mean(r['third_abs'][control]-r['third_abs']['online'] for r in data if r['seed']==seed)
              for seed in seeds]
        gains[control]=dict(by_seed=gain,trim=mean(sorted(gain)[:-1]))
    all_score=scores['all']['third']
    good=(all_score['online']<min(all_score['nominal'],all_score['ten'])
          and scores['slow']['third']['online']<=.80*scores['slow']['third']['nominal']
          and all(s['third']['online']<=s['third']['nominal']+5 for s in scores.values()))
    print(good,gains,absent)
    out=dict(keep=good,scores=scores,gains=gains,absent=absent,details=data,
             hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
