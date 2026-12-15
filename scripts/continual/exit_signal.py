"""CL143. Diagnose directional errors and check the first outgoing optical packet."""
from collections import Counter
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import exit_capture as new, wide_capture as old
from .exit_capture import ROOT,PLAN,_read,_write,digest

FLIGHT = Path('artifacts/tt25/recorded-flight.json')


def project(packet,spin=(0.,0.,0.),drag=.13,lift=0.):
    """Unconstrained free flight to tabletop. Use no spin for the camera signal."""
    x,y,z,u,v,w = map(float,packet)
    a,b,c = spin
    h = 1./480
    net = None
    for _ in range(1000):
        f = 1.-drag*h*(u*u+v*v+w*w)**.5
        u,v,w = (u*f+h*lift*(b*w-c*v),v*f+h*lift*(c*u-a*w),w*f+h*(lift*(a*v-b*u)-9.81))
        a,b,c = a*(1.-h*.18),b*(1.-h*.18),c*(1.-h*.18)
        if y<0.<=y+h*v:
            net = z-w*y/v
        if w<0 and z+w*h<=.78:
            t = max(0.,(.78-z)/w)
            return [x+t*u,y+t*v,net]
        x,y,z = x+h*u,y+h*v,z+h*w
    raise ValueError('unbounded flight')


def observe(window):
    for tick,x in window.get('outgoing',[]):
        if x is not None and x[4]>.85:
            return tick,project(x)
    return None,None


def kind(xy):
    if xy is None:
        return 'other'
    x,y,z = xy
    if z is None or z<.9325 or y<=0.:
        return 'short'
    side = abs(x)>.7625
    deep = y>1.37
    if side and deep:
        return 'both'
    return 'side' if side else 'long' if deep else 'in'


def episode(p,k,first,coef):
    w = p['windows'][k]
    tick,forecast = observe(w)
    u = p['placements']['delivered'][k]
    contact = u.get('near_contact')
    edge = None
    actual = None
    predicted = 'miss'
    if contact:
        edge = float(1000*np.linalg.norm(np.subtract(contact['location'],contact['racket'])))
        e = next((v for v in p['events'] if v.get('collider')=='learner_racket' and
                  v['kind']=='separation' and v['time']>=contact['time']),None)
        if e:
            actual = project([*e['ball'],*e['velocity']],e['spin'],*coef)
            predicted = 'back' if e['velocity'][1]<=0. else kind(actual)
        else:
            predicted = 'other'
    tag = 'earned' if k else 'first' if first else 'serve'
    paid = p['credit'][k]['legal']
    return dict(launch=p['card']['id'],leg=k,tag=tag,hit=bool(contact),mm=edge,
        paid=paid,category='legal' if paid else 'other' if predicted=='in' else predicted,
        expected=predicted,actual=actual,optical=forecast,tick=tick)


def summarize(rows):
    observed = [r for r in rows if r['optical'] is not None and r['actual'] is not None]
    errors = np.array([np.abs(np.subtract(r['optical'][:2],r['actual'][:2])) for r in observed])
    losses = [r for r in rows if r['hit'] and not r['paid']]
    wins = [r for r in rows if r['paid']]
    def seen(items):
        return [sum(r['optical'] is not None for r in items),len(items)]
    def correct(axis,bound):
        group = [r for r in rows if r['actual'] and abs(r['actual'][axis])>bound and r['actual'][1]>0.]
        read = [r for r in group if r['optical']]
        return [int(sum(r['optical'][axis]*np.sign(r['actual'][axis])>bound for r in read)),len(read),len(group)]
    return dict(n=len(rows),classes=dict(Counter(r['category'] for r in rows)),wins=seen(wins),faults=seen(losses),
        miss_readings=seen([r for r in rows if not r['hit']]),edge_losses=sum(r['mm']>=74 for r in losses),
        edge_wins=sum(r['mm']>=74 for r in wins),matched=sum((r['expected']=='in')==r['paid'] for r in rows),
        errors=np.percentile(errors,[50,90],axis=0).tolist() if observed else None,
        side=correct(0,.7625),long=correct(1,1.37))


def panel(cap,ix,coef,files):
    rows = []
    for j in ix:
        for slot in range(4):
            data = cap.ROOT/f'cuts-{slot}.npz'
            meta = data.with_suffix('.json')
            files.update([data,meta,cap.SOURCES[j]/'results.json'])
            with np.load(data) as f:
                found = f['index'][f['index'][:,0]==j]
            keys = []
            for i in range(4):
                path = cap.source(j,slot,i)
                g = _read(path)
                files.add(path)
                first = True
                count = 0
                for z,p in enumerate(g['points']):
                    assert count==p['opening_count']
                    for k in range(len(p['windows'])):
                        row = episode(p,k,first,coef)
                        count += row['paid']
                        first = False
                        key = [j,slot,i,z,k]
                        keys.append(key)
                        rows.append(dict(index=key,**row))
                assert count==g['returns'] and not first
            np.testing.assert_array_equal(keys,found)
    groups = {t:summarize([r for r in rows if r['tag']==t]) for t in ('first','earned','serve')}
    total = summarize(rows)
    x,y = total['errors'][0]
    n,m = total['faults']
    return dict(total=total,groups=groups,passed=n*2>=m and x<.15 and y<.25,rows=rows)


def report():
    start = process_time()
    coef = _read(FLIGHT)['held_scores']['match_fit']['coefficients']
    files = {PLAN,Path(__file__),FLIGHT,Path(old.__file__),Path(new.__file__)}
    cost = 0.
    for cap in (new,old):
        for i in range(4):
            receipt = _read(cap.ROOT/f'cuts-{i}.json')
            assert all(digest(f)==v for f,v in receipt['pins'].items())
            if cap is new:
                cost += receipt['cpu']
    panels = {k:panel(cap,ix,coef,files) for k,cap,ix in
              [('earlier',old,range(3)),('stock',new,range(2)),('wide',new,range(2,4))]}
    return dict(panels=panels,passed=all(panels[k]['passed'] for k in ('earlier','stock')),
                capture=cost,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['capture'],d['cpu'])
    for name,p in d['panels'].items():
        print(name,p['total'])
        for t,row in p['groups'].items():
            print(t,row['classes'],row['edge_losses'],row['faults'])
