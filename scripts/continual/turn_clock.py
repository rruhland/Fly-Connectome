"""CL1104. Reuse or separate delayed optical evidence across a reversal."""
import gzip
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import median,mean
import subprocess
from time import process_time

from . import gap_bridge as bridge

ROOT = Path('artifacts/cl1104_turn_clock')
ROLES = ('separate','pooled','early','frozen','earth','interval','local')


def low(mark):
    a,b,c = mark[-3:]
    return b[2]<min(3.8,a[2],c[2])


def arrival(trio,accel):
    (_,_,z),(_,t,x),(_,u,y) = trio
    if accel>=0 or y<=z:
        return None
    v = (y-x)/(u-t)+.5*accel*(u-t)
    return 1000*(u+(-v-sqrt(v*v-2*accel*(y-z)))/accel)


def forecast(trio,prior,approaches,returns,intervals):
    assert len(trio)==3
    def combine(seed,values):
        return (seed+sum(values))/(1+len(values))
    accels = dict(separate=combine(prior,returns),early=combine(prior,approaches),
                  pooled=combine(prior,approaches+returns),frozen=prior,
                  earth=combine(bridge.GRAVITY,returns),
                  local=bridge.fit(*[x[1:] for x in trio]))
    out = {k:arrival(trio,a) for k,a in accels.items()}
    out['interval'] = 1000*trio[0][1]+mean(intervals) if intervals else None
    return out


def observe(seed,marks,prior,approaches,returns,intervals):
    row = dict(seed=seed,activated=bool(marks),n=len(returns))
    seen = []
    first = None
    for read,t,y in marks:
        if read<0 or y is None:
            continue
        seen.append((read,t,y))
        if len(seen)<3:
            continue
        if first is not None and len(seen)==first+3:
            trio = seen[first:]
            early = bridge.score({seed:[p for p in marks if p[0]<=read]},prior)[0]
            if 'lesson' in early:
                approaches.append(early['lesson'])
            row.update(decision=read,trio=trio,at=forecast(trio,prior,approaches,returns,intervals))
        if not low(seen):
            continue
        if first is None:
            first = len(seen)-2
            continue
        _,end,_ = seen[-2]
        a,b,c = row['trio']
        row.update(target=1000*end,lead=1000*end-row['decision'])
        if end>c[1] and c[2]>a[2]:
            label = bridge.fit(b[1:],c[1:],(end,a[2]))
            row.update(lesson=label)
            returns.append(label)
            intervals.append(1000*(end-a[1]))
        break
    return row


def run(history,prior):
    past = [],[],[]
    return [observe(seed,v,prior,*past) for seed,v in history.items()]


def report(rows,field):
    def eligible(r,k):
        return field in r and r.get('at',{}).get(k) is not None
    def err(r,k):
        return r['at'][k]-r[field]
    def one(seq,k):
        e = [err(r,k) for r in seq if eligible(r,k)]
        return dict(n=len(e),mae=mean(map(abs,e)),bias=mean(e),worst=max(map(abs,e))) if e else dict(n=0)
    def summary(seq):
        return {k:one(seq,k) for k in ROLES}
    leads = [r[field]-r['decision'] for r in rows if field in r and 'decision' in r]
    later = [r for r in rows if r['n']]
    checks = {}
    for k in ROLES[1:]:
        both = [r for r in later if eligible(r,k) and eligible(r,'separate')]
        if both:
            ds = [abs(err(r,k))-abs(err(r,'separate')) for r in both]
            checks[k] = dict(n=len(ds),gain=sum(ds),omit=sum(ds)-max(ds),passed=sum(ds)>max(ds)
                             and one(both,'separate')['mae']<=.9*one(both,k)['mae'])
    return dict(n=len(rows),active=sum(r['activated'] for r in rows),available=sum(field in r for r in rows),
                decisions=sum('decision' in r for r in rows),lead=median(leads) if leads else None,
                short=sum(t<100 for t in leads),late=sum(t<=0 for t in leads),checks=checks,
                all=summary(rows),later=summary(later),first=summary([r for r in rows if not r['n']]))


def main():
    t = process_time()
    path = bridge.ROOT/'results.json'
    data = json.loads(path.read_text())
    files = {path,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,data['pins'])}
    raw = subprocess.check_output(['git','show',data['desk']])
    assert sha256(raw).hexdigest()==data['digest']
    prior = data['prior']
    rows = {'desk':run(bridge.desk(raw),prior)}
    physical = {}
    for n in (1094,1096):
        rows[n] = []
        for i in range(4):
            f = next(ROOT.parent.glob(f'cl{n}_*/part-{i}.json.gz'))
            assert f in files
            seq = json.loads(gzip.decompress(f.read_bytes()))
            history = {}
            for r in seq:
                if r['role']!='carry' or r['level'] is None:
                    continue
                history[r['seed']] = bridge.simulated(r)
                if history[r['seed']] and len(r['contacts'])>=2:
                    begin = next(d['gate']['read'] for d in r['detections'] if d['gate']['verified'])
                    physical[r['seed']] = 1000*(r['contacts'][1]['time']-begin)
            rows[n].extend(run(history,prior))
    stats = {k:report(seq,'target') for k,seq in rows.items()}
    actual = {}
    for n in (1094,1096):
        for r in rows[n]:
            if r['seed'] in physical:
                r['collision'] = physical[r['seed']]
        actual[n] = report(rows[n],'collision')
    d = dict(rows=rows,stats=stats,actual=actual,cpu=process_time()-t,
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    for k,z in [*stats.items(),*actual.items()]:
        print(k,z['available'],z['lead'],[(r,x['n'],round(x.get('mae',0),2)) for r,x in z['later'].items()])
    print(d['cpu'])


if __name__=='__main__':
    main()
