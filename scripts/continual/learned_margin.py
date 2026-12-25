"""CL1047. Learn the realized movement at a public crossing, including later corrections."""
import json
from pathlib import Path
from statistics import mean
from time import process_time
import numpy as np

from . import speed_margin as rule,flight_duration as timing,camera_carry as earlier
from .speed_margin import check,load,score,sim,fit,rates

ROOT = Path('artifacts/cl1047_learned_margin')
GRAVITY = -json.loads(timing.vision.GRAVITY.read_text())['symmetric'][0][3]


def opportunities(trace):
    visited = set()
    for j,n,cue,h in timing.forecasts(trace):
        if n>=3 and n not in visited and 2<h<=5:
            visited.add(n)
            yield j,n


def features(trace,origin,params):
    v = trace[-1]
    a,e = v['readout'],v['effect']
    approach = e['cue']['rise'] if e['cue'] else -e['request']['incoming']
    m = rule.margin(trace,origin,dict(local=params))
    u = np.array(trace[-2]['issued'][1:4])
    q = np.array(v['encoder'])
    # Dimensionless coordinates. One degree is a typical joint excursion.
    x = [1.,(approach-1.5)/.25,(a['h']-3.5)/1.5,float(bool(e['cue'])),a['aim'],
         m['clip_bank']/150,m['reverse_bank']/150,float((q-origin).sum()/3),
         float((q-u)@rates.LEVER/10),float((q-np.array(trace[-2]['encoder']))@rates.LEVER/5),
         float((u-origin).sum()/3),m['clip_local']/150,m['reverse_local']/150,params['gain']]
    return x


def feedback(trace,params,age):
    if not any(v['obs']['allowed'] for v in trace):
        return {}
    packets = [(j/30,t['obs']['samples']) for j,t in enumerate(trace)]
    labels = timing.vision.lows(packets,GRAVITY,age*.001)
    z = np.array([v['encoder'] for v in trace])@rates.LEVER
    ticks = np.arange(len(z))/30
    result = {}
    for j,n in opportunities(trace):
        if n>len(labels):
            continue
        t = labels[n-1]['time']
        if t is None or not j/30<t<=ticks[-1] or abs(30*t-j-trace[j]['readout']['h'])>2:
            continue
        speed = np.interp(t,(ticks[:-1]+ticks[1:])/2,np.diff(z)*30)
        if params['gain']:
            speed += params['gain']*fit.fit.signal(ticks,z,[t],params['w'],params['d'],True)[0]
        result[n] = float(speed)
    return result


def stream(m,role,g):
    rows = [r for r in sim.play.read(m.path(g)) if r['role']==role]
    first = rows[0]
    params = fit.fit.identify(fit.fit.camera.observe(first['trace'],0,2.,0.),first.get('delay_ms',50.))
    for r in rows[1:]:
        trace = r['trace']
        records = []
        for j,n in opportunities(trace):
            x = features(trace[:j+1],np.asarray(r['prefix']['origin'][1:4]),params)
            records.append(dict(n=n,i=trace[j]['i'],x=x))
        labels = feedback(trace,params,r.get('delay_ms',50.))
        for v in records:
            v.update(lesson=labels.get(v['n']))
        yield r,records


def update(model,records):
    a,b = model
    for v in records:
        if v['lesson'] is not None:
            a += np.outer(v['x'],v['x'])
            b += np.asarray(v['x'])*v['lesson']


def solve(model,dim=14):
    a,b = model
    return np.linalg.solve(a[:dim,:dim]+np.eye(dim),b[:dim])


def initial():
    return np.zeros((14,14)),np.zeros(14)


def panel(m,role,prior):
    data = []
    for g in range(4):
        cold = initial()
        carry = tuple(v.copy() for v in prior)
        for r,records in stream(m,role,g):
            for v in records:
                x = np.array(v['x'])
                values = {k:float(x[:d]@solve(p,d)) for k,p,d in (
                    ('cold',cold,14),('carry',carry,14),('fixed',prior,14),
                    ('without',prior,11),('flight',prior,2))}
                values.update(bank=float(x[5]*150),local=float(x[11]*150))
                v.update(values=values)
            for model in (cold,carry):
                update(model,records)
            if r['level'] is None:
                assert not records
                continue
            # Evaluator only. No true event data in the statistics above.
            for v in records:
                n = v['n']
                if n<=len(r['contacts']) and 30*r['contacts'][n-1]['time']>v['i']:
                    speed = 1000*r['contacts'][n-1]['speed']
                    v.update(third=speed,fast=int(speed>50))
            data.append(dict(g=g,seed=r['seed'],records=records))
    return data


def summarize(data,third):
    records = [v for r in data for v in r['records'] if (v['n']==3)==third]
    rows = [v for v in records if 'third' in v]
    learned = [v for v in rows if v['lesson'] is not None]
    scores = {k:dict(mae=mean(abs(r['values'][k]-r['third']) for r in rows),
                     order=rule.order(rows,k,'fast'),flags=sum(r['values'][k]<50 for r in rows),
                     true_flags=sum(r['values'][k]<50 and not r['fast'] for r in rows))
              for k in rows[0]['values']}
    return dict(n=len(records),valid=len(rows),slow=sum(1-r['fast'] for r in rows),labels=len(learned),
                label_mae=mean(abs(r['lesson']-r['third']) for r in learned),scores=scores)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    for m in (rule,timing,earlier):
        ref = load(m.ROOT/'results.json',files)
        files.update(map(Path,ref['pins']))
    model = initial()
    for g in range(4):
        for r,records in stream(fit.base.source,'nearest',g):
            update(model,records)
    data = {m.ROOT.name:panel(m,k,model) for m,k in ((fit.base,'startup'),(earlier,'nearest'))}
    parts = {k:dict(third=summarize(v,True),later=summarize(v,False)) for k,v in data.items()}
    tests = [v['third']['scores'] for v in parts.values()]
    passed = [k for k in ('fixed','carry','without') if all(p[k]['mae']<min(p['flight']['mae'],p['local']['mae'])
              and p[k]['order']>=.8 for p in tests)]
    result = dict(data=data,parts=parts,passed=passed,model=[v.tolist() for v in model],
                  cpu=process_time()-start,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(passed,result['cpu'],model[0][0,0])
    for k,v in parts.items():
        print(k,v['third'])


if __name__=='__main__':
    main()
