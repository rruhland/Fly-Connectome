"""CL793. How much of the previous flight clock can the current images replace?"""
import json
from pathlib import Path
from statistics import mean, median
from time import process_time
from . import early_rise as optics, transfer_clock as records

ROOT=Path('artifacts/cl793_rising_evidence')
METHODS=('one','two','velocity')
G=optics.G


def from_height(p,cue):
    # The elapsed flight time is measured on the same nominal observation
    # clock as the incoming estimate. The surface is assumed level here.
    t=p['t']-1/30
    age=t-cue['time']+2*cue['rise']/G
    if age<=0 or p['z']<=.026:
        return None
    return t+2*(p['z']-.026)/(G*age)


def snapshot(trace,n):
    predictions={}
    prev=None
    seen=0
    for x in trace:
        now=(x['i']+15)/30
        e=x['effect']
        if e['n']>n:
            if e['n']==n+1 and e['label']:
                predictions['confirmed']=[now,e['request']['time']]
            break
        cue=(x['initial'] if not n else e['cue']) if e['n']==n else None
        if cue:
            predictions.setdefault('original',[now,cue['time']])
        for p in x['obs']['samples']:
            if p is None:
                prev=None
                continue
            assert p['t']<=now+1.e-8
            before,prev=prev,p
            if not (before and cue and p['vz']>0 and 0<p['t']-before['t']<=.085):
                continue
            first=seen==0
            seen+=1
            if first:
                predictions['one']=[now,from_height(p,cue)]
            elif before['vz']>0 and 'two' not in predictions:
                predictions['two']=[now,from_height(p,cue)]
                t=optics.crossing(p,p['t']-before['t'])
                predictions['velocity']=[now,None if t is None else t+.5]
    return predictions


def evaluate(r,n,prior,group):
    pred=snapshot(r['trace'],n)
    row=dict(seed=r['seed'],group=group,level=r['level'],mode=r['mode'],offer=r['offer'],
             contact=len(r['contacts'])>n+1,opening='original' in pred,forecasts=pred)
    if not row['contact'] or not row['opening']:
        return row
    actual=r['contacts'][n+1]['time']+.5
    start,base=pred['original']
    if not n:
        pred['previous']=[start,base+(prior or 0.)]
        pred['sign']=[start,base+(0. if not prior else (1. if prior>0 else -1.)/30)]
    scores={}
    keys=('original',*METHODS,'confirmed')+(('previous','sign') if not n else ())
    for k in keys:
        at,t=pred.get(k,[None,None])
        used=bool(t is not None and t>at)
        scores[k]=dict(used=used,error=1000*((t if used else base)-actual),
                       lead=1000*(actual-at) if used else None,
                       ahead=1000*(pred['confirmed'][0]-at) if used and 'confirmed' in pred else None)
    return dict(row,scores=scores,actual=actual)


def summarize(rows):
    good=[r for r in rows if 'scores' in r]
    def score(k):
        g=[r['scores'][k] for r in good]
        errors=[abs(v['error']) for v in g]
        leads=[v['lead'] for v in g if v['used']]
        advance=[v['ahead'] for v in g if v['ahead'] is not None]
        return dict(mean=mean(errors),median=median(errors),used=len(leads),lead=median(leads) if leads else None,
                    by100=sum(t>=100-1.e-7 for t in leads),by167=sum(t>=167-1.e-7 for t in leads),
                    before=sum(x>0 for x in advance),earlier_ms=median(advance) if advance else None)
    return dict(n=len(rows),contacts=sum(r['contact'] for r in rows),eligible=len(good),
                **{k:score(k) for k in good[0]['scores']})


def grade(rows,n):
    def subset(f):
        return summarize([r for r in rows if f(r)])
    scores=dict(all=summarize(rows),initial=subset(lambda r:r['offer']==0),
                surprise=subset(lambda r:r['offer'] in (3,6)),repeats=subset(lambda r:r['offer']%3!=0),
                low=subset(lambda r:r['level']==.70),high=subset(lambda r:r['level']==.84),
                roll=subset(lambda r:r['mode']=='roll'),slow=subset(lambda r:r['mode']=='slow'))
    drops=[subset(lambda r:r['group']!=j) for j in range(8)]
    s=scores['all']
    trim={k:min(p['original']['mean']-p[k]['mean'] for p in drops) for k in METHODS}
    def passes(k):
        return (s[k]['mean']<=.8*s['original']['mean'] and s[k]['by100']>=.75*s['contacts']
                and all(scores[level][k]['mean']<scores[level]['original']['mean'] for level in ('low','high'))
                and (n==1 or (trim[k]>0 and scores['surprise'][k]['mean']<scores['surprise']['previous']['mean'])))
    chosen=max((k for k in METHODS if passes(k)),key=lambda k:s[k]['lead'],default=None)
    return dict(scores=scores,trim=trim,chosen=chosen,rows=rows)


def report():
    data=[[],[]]
    for group in range(8):
        prior=None
        for r in records.read(records.target,'plain',group):
            for n,g in enumerate(data):
                g.append(evaluate(r,n,prior,group))
            note=r['trace'][-1]['lesson']
            if note:
                prior=note['delta']
    return {str(n+2):grade(g,n) for n,g in enumerate(data)}


if __name__=='__main__':
    start=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for n,g in d.items():
        print(n,g['chosen'],g['trim'])
        for k,s in g['scores'].items():
            print(k,s['contacts'],s['eligible'],{a:round(v['mean'],1) for a,v in s.items() if type(v)==dict})
            if k=='all':
                for a,v in s.items():
                    if type(v)==dict:
                        print(a,v)
    print('CPU',process_time()-start)
