"""CL1486. Self-calibration by finding a shared ball impulse in tool coordinates."""
from itertools import product
from pathlib import Path
from time import process_time
import gzip
import hashlib
import json
import numpy as np

ROOT = Path('artifacts/cl1486_impact_frame')
SOURCES = ('cl488_fresh_revision/online/live-0','cl523_rolling_mode/rolling/live-0',
           'cl651_fresh_motion/carry/live-3')
ARCHIVES = ('cl370_single_lesson','cl371_lesson_repeat')
OFFSETS = (-1.,-.5,0.,.5,1.)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path,files):
    files.add(path)
    d = json.loads(gzip.decompress(path.read_bytes()))
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d


def encounter(history):
    # Ordered pairs of public ball packets and corresponding encoder samples.
    incoming = None
    for i,(x,q) in enumerate(history):
        if x is None:
            continue
        if x[4]<-.85 and x[1]<-1.:
            incoming = i,np.array(x)
        if incoming is None or x[4]<=.85:
            continue
        j,a = incoming
        dt = (i-j)/60.
        if dt>.35:
            return None
        g = np.array([0.,0.,-9.81])
        b = np.array(x)
        # Rewind the outgoing parabola to the last incoming observation.
        dv = b[3:]-g*dt-a[3:]
        if np.linalg.norm(dv)<2.:
            return None
        delta = a[:3]-(b[:3]-b[3:]*dt+.5*g*dt*dt)
        t = j+60.*(dv@delta)/(dv@dv)
        if not 1<=t<=i-1:
            return None
        angles = []
        for tau in OFFSETS:
            k = int(t+tau)
            if k>=i:
                angles.append(np.array(q[:5]))
            else:
                p = np.array(history[k][1][:5])
                angles.append(p+(t+tau-k)*(np.array(history[k+1][1][:5])-p))
        return dict(read=i,time=float(t),v=(dv/np.linalg.norm(dv)).tolist(),
                    q=np.asarray(angles).tolist())
    return None


def components(q,v,signs):
    # The distal plane is spanned by the lateral and final pitch-normal axes.
    pan = q[:,0]*signs[0]
    pitch = np.sum(q[:,1:4],axis=1)*signs[1]
    roll = q[:,4]*signs[2]
    x,y,z = v.T
    a = x*np.cos(pan)+y*np.sin(pan)
    b = (x*np.sin(pan)-y*np.cos(pan))*np.sin(pitch)+z*np.cos(pitch)
    return (a+1j*b)*np.exp(-1j*roll)


def project(records,key,swap=0):
    q = np.array([r['q'][key['offset']] for r in records])
    v = np.array([r['v'] for r in records])
    return components(np.roll(q,swap,axis=0),v,key['signs'])


def fit(records):
    best = None
    for i,signs in product(range(len(OFFSETS)),product((-1,1),repeat=3)):
        key = dict(offset=i,signs=signs)
        aligned = project(records,key)
        avg = np.mean(aligned**2)
        key.update(phase=float(.5*np.angle(avg)),concentration=float(abs(avg)))
        if best is None or key['concentration']>best['concentration']:
            best = key
    return best


def estimate(records,key,swap=0):
    r = project(records,key,swap)*np.exp(-1j*key['phase'])
    return np.clip(key['signs'][2]*.5*np.angle(r**2),-.24,.24)


def training(files):
    records,ids,n = [],set(),0
    for name in SOURCES:
        d = read(ROOT.parent/(name+'.json.gz'),files)
        for game in d['games']:
            ids.update(p['card']['id'] for p in game['points'])
            base = 0
            for p in game['points']:
                for r in game['requests']:
                    j = r['tick']-base
                    if 0<=j<len(p['obs']):
                        n += 1
                        e = encounter([(x,q) for _,x,q,_ in p['obs'][j:j+60]])
                        if e:
                            records.append(e)
                base += len(p['obs'])
    return fit(records),ids,(len(records),n)


def summary(rows,angle,key):
    history = []
    errors = []
    for r in rows:
        prev = history[-1] if history else 0.
        median = float(np.median(history[-3:])) if history else 0.
        prediction = dict(last=prev,carry=median,fixed=.105*float(np.sign(prev)),zero=0.)
        errors.append({k:abs(v-angle) for k,v in prediction.items()})
        r['prior'] = prediction
        if r['observation']:
            history.append(float(estimate([r['observation']],key)[0]))
            r['reading'] = history[-1]
    changes = [r['observation'] for r in rows if r['observation']]
    assert len(changes)==len(history)>1
    def stats(x):
        delta = abs(x-angle)
        return dict(median=float(np.median(x)),median_error=float(np.median(delta)),
                    correct=int(sum(delta<=.04)),direction=int(sum(x*angle>0)))
    ready = [r for r in rows if r['active']]
    return dict(n=len(rows),active=len(ready),read=len(history),
                seen_on_failure=sum(bool(r['observation']) and not r['paid'] for r in ready),
                failures=sum(not r['paid'] for r in ready),single=stats(np.array(history)),
                swapped=stats(estimate(changes,key,len(history)//2)),
                prior_mae={k:float(np.mean([r[k] for r in errors])) for k in errors[0]})


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    model,ids,n = training(files)
    print(n,model,flush=True)
    results = []
    for archive in ARCHIVES:
        for slot,angle in enumerate((0.,.11,-.11)):
            data = read(ROOT.parent/archive/f'live-{slot}.json.gz',files)
            rows = []
            for r in data['rows']:
                assert r['id'] not in ids
                begin = r['req'].get('tick')
                obs = None if begin is None else encounter([(x,q) for _,x,q,_ in r['obs'][begin:begin+60]])
                rows.append(dict(id=r['id'],active=begin is not None,paid=bool(r['side']),observation=obs))
            stats = summary(rows,angle,model)
            print(archive,angle,stats,flush=True)
            results.append(dict(source=archive,angle=angle,stats=stats,rows=rows))
    passed = all(s['read']>=.7*s['n'] and 3*s['single']['correct']>=2*s['read']
                 for r in results if r['angle'] for s in [r['stats']])
    doc = dict(passed=passed,model=model,n=n,results=results,ids=sorted(ids),cpu=process_time()-start,
               pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in sorted(files)})
    with (ROOT/'results.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')
    print('screen',passed,doc['cpu'])


if __name__=='__main__':
    main()
