"""CL1235. Distill a late camera revision into the initial approach forecast."""
import gzip
import json
from pathlib import Path
from statistics import median,mean
from time import process_time
import numpy as np
from .fourth_margin import BASE,linear,energy

ROOT = Path('artifacts/cl1235_cue_lessons')
FIT = ROOT/'fit.json'
TRAIN = [('cl1199_frame_play',('guided',)),('cl1219_response_return/switch',('carry',)),
         ('cl1228_motion_lessons',('medium','high'))]
SHORT = 6


def features(trace,j,origin):
    t = trace[j]
    e = t['effect']
    c = e['cue']
    phase = (c['at']-e['request']['time'])*30
    q = np.asarray([a['encoder'] for a in trace[j-5:j+1]])/linear.STEP
    u = np.asarray([a['issued'][1:4] for a in trace[j-6:j]])/linear.STEP
    ref = np.array(origin[1:4])/linear.STEP
    x = [1.,(c['rise']-1.4)/.35,(c['speed']-.15)/.12,(c['ratio']-.70)/.1,
         (phase-1.)/.5,float(e['n']>1),ref.mean()/16,(q[-1]-ref).mean()/12,
         (u[-1]-q[-1]).mean()/10,*np.diff(q.mean(axis=1))/6,*np.diff(u.mean(axis=1))/6]
    return list(map(float,x))


def forecasts(r):
    seen = set()
    for j,t in enumerate(r['trace']):
        e = t['effect']
        n = e['n']
        if not e['cue'] or n in seen or t['stopped'] or not t['started']:
            continue
        seen.add(n)
        assert e['cue']['at']==t['obs']['now']+.5 or abs(e['cue']['at']-t['obs']['now']-.5)<1.e-9
        yield j,n,features(r['trace'],j,r['prefix']['origin'])


def lessons(r):
    ts = r['trace']
    for j,n,x in forecasts(r):
        # A new inferred flight closes the preceding approach.
        for k in range(j+1,len(ts)):
            e = ts[k]['effect']
            if e['n']==n+2:
                assert e['label'] and ts[k-1]['effect']['n']==n+1
                target = ts[k-1]['effect']['request']['time']
                residual = (target-ts[j]['effect']['cue']['time'])*1000
                yield dict(x=x,y=max(-100.,min(100.,residual)),at=k,j=j,n=n)
                break


def rows(root,roles):
    for g in range(4):
        with gzip.open(root/f'part-{g}.json.gz') as f:
            for r in json.load(f):
                if r['role'] in roles and r['level'] is not None:
                    yield g,r


def fit():
    data = [v for name,roles in TRAIN for g,r in rows(ROOT.parent/name,roles) for v in lessons(r)]
    x = np.asarray([v['x'] for v in data])
    y = np.array([v['y'] for v in data])
    def model(a):
        gram = a.T@a+np.eye(a.shape[1])*8
        return dict(w=np.linalg.solve(gram,a.T@y).tolist(),inverse=np.linalg.inv(gram).tolist())
    return dict(n=len(data),motor=model(x),optical=model(x[:,:SHORT]))


def grade(model):
    records = []
    missing = []
    for g,r in rows(BASE,('fresh',)):
        hits = r['contacts']
        seen = set()
        for j,n,x in forecasts(r):
            t = r['trace'][j]
            if n+1>=len(hits) or hits[n+1]['time']<=t['obs']['now']:
                continue
            seen.add(n+2)
            v = (t['effect']['cue']['time']-.5-hits[n+1]['time'])*1000
            def error(k):
                w = model[k]['w']
                return v+float(np.clip(np.dot(w,x[:len(w)]),-65.,65.))
            records.append(dict(seed=r['seed'],g=g,contact=n+2,raw=v,motor=error('motor'),
                optical=error('optical'),active=all(h['rise']>=.045 and h['speed']>.05 for h in hits[1:n+1])))
        missing.extend([r['seed'],k] for k in range(3,len(hits)+1) if k not in seen)
    def stats(v):
        d = {}
        for k in ('raw','optical','motor'):
            errors = [abs(r[k]) for r in v]
            changes = [sum(abs(r['raw'])-abs(r[k]) for r in v if r['g']==g) for g in range(4)]
            d[k] = dict(n=len(v),median=median(errors),mean=mean(errors),gains=changes,
                        outside=sum(changes)-max(changes))
        return d
    return dict(records=records,missing=missing,all=stats(records),
                third=stats([r for r in records if r['contact']==3 and r['active']]),
                fourth=stats([r for r in records if r['contact']==4 and r['active']]))


def main():
    start = process_time()
    model = fit()
    payload = json.dumps(model,allow_nan=False)+'\n'
    if FIT.exists():
        assert FIT.read_text()==payload
    else:
        FIT.write_text(payload)
    d = grade(model)
    files = {Path(__file__),Path(energy.__file__),Path(linear.__file__),ROOT/'PROTOCOL.md',FIT,
             ROOT.parent/'cl1234_fourth_margin/results.json'}
    for folder in [BASE,*[ROOT.parent/name for name,_ in TRAIN]]:
        p = folder/'results.json'
        files.update([p,*map(Path,json.loads(p.read_text())['pins'])])
    d.update(cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):energy.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print('Training examples',model['n'],'cpu',d['cpu'])
    for k in ('all','third','fourth'):
        print(k,d[k]['raw']['n'],[(j,round(v['median'],2),round(v['mean'],2),round(v['outside'],1)) for j,v in d[k].items()])


if __name__=='__main__':
    main()
